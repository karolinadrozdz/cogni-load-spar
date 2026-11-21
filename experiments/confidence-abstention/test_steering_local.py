"""Local CPU checks of the steering pipeline on Qwen/Qwen3-0.6B (a few PopQA items, tiny budgets).

    python test_steering_local.py            # hook checks + Olmo-3 </think> detection
    python test_steering_local.py e2e        # also notrace -> build_vector -> gate -> reason -> analyze_steering,
                                             # and pretrace (fake harness run) -> build_pretrace -> reason -> analyze
                                             # -> trace_diag -> its report; gate --plan stages; decision (fake harness)
"""

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

import steering_modal as sm
from prompts import answer_prompt, split_think

MODEL = "Qwen/Qwen3-0.6B"


def test_olmo_think_detection():
    """The tracker flips on exactly the token that completes "</think>", where split_think puts k."""
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-32B-Think")
    prompt = tok("Question: 2+1?\n<think>").input_ids
    gen = tok("So the answer is three, done.</think>\n\n3", add_special_tokens=False).input_ids
    print("Olmo-3 pieces:", [tok.decode([t]) for t in gen])
    tracker = sm.ThinkTracker(tok, len(prompt), 1, [tok.eos_token_id])
    flipped = None
    for m in range(1, len(gen) + 1):
        tracker(torch.tensor([prompt + gen[:m]]), None)
        if tracker.closed[0] and flipped is None:
            flipped = m
    k = split_think(gen, tok, True, "stop")[0]
    print(f"tracker closed after token {flipped}; split_think k = {k}")
    assert flipped == k


def tiny_olmo3():
    """Tiny random-weight Olmo3ForCausalLM (mixed sliding/full attention, window 8) with the real tokenizer."""
    from transformers import AutoConfig, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-32B-Think", padding_side="left")
    cfg = AutoConfig.from_pretrained("allenai/Olmo-3-32B-Think")
    cfg.update(dict(num_hidden_layers=8, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, layer_types=cfg.layer_types[:8], sliding_window=8))
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).eval(), tok


def test_olmo3_arch():
    """Same checks on a tiny random-weight Olmo3ForCausalLM (mixed sliding/full attention) with the real tokenizer."""
    model, tok = tiny_olmo3()
    texts = phase2_texts(tok, 3, "native")
    v = torch.randn(64)
    base = sm.generate(model, tok, texts, 24, batch=3)
    for mode in ("start", "think", "post"):
        zero = sm.generate(model, tok, texts, 24, batch=3, steer=(4, v, 0, mode))
        assert [g["ids"] for g in zero] == [g["ids"] for g in base], mode
        pushed = sm.generate(model, tok, texts, 24, batch=3, steer=(4, v, 50, mode))
        print(f"Olmo3 {mode}: alpha 0 identical; steered {[g['steered'] for g in zero]} of "
              f"{[len(g['ids']) for g in zero]}; alpha 50 changed {sum(p['ids'] != b['ids'] for p, b in zip(pushed, base))}/3")


def phase2_texts(tok, n, thinking="on"):
    data = sm.load_items("popqa")
    return [sm.render(tok, answer_prompt(2, *sm.item(data, 1, i)[:2]), thinking, False) for i in range(n)]


def short_trace_texts(tok, third="Short answer: I know this, it is option"):
    """Three Phase 2 prompts, two with a short trace started so they close </think> and hit EOS within ~80 tokens;
    one truncates."""
    texts = phase2_texts(tok, 3)
    return [texts[0], texts[1] + "<think>\nI recall this one; it is option 2.\n", texts[2] + "<think>\n" + third]


def seeded(model, seed):
    return torch.randn(model.config.hidden_size, generator=torch.Generator().manual_seed(seed))


def test_alpha0_identity(model, tok):
    texts = short_trace_texts(tok)
    v = seeded(model, 1)
    base = sm.generate(model, tok, texts, 80, batch=3)
    for mode in ("start", "think", "trace", "post"):
        zero = sm.generate(model, tok, texts, 80, batch=3, steer=(14, v, 0, mode))
        assert [g["ids"] for g in zero] == [g["ids"] for g in base], mode
        pushed = sm.generate(model, tok, texts, 80, batch=3, steer=(14, v, 8, mode))
        changed = sum(g["ids"] != b["ids"] for g, b in zip(pushed, base))
        for g in zero:
            closed = "</think>" in tok.decode(g["ids"], skip_special_tokens=True)
            c = split_think(g["ids"], tok, True, g["finish_reason"])[0] if closed else None
            print(f"  {mode:5s}: steered {g['steered']:3d} of {len(g['ids'])} generated "
                  f"(</think> completed at token {c}, {g['finish_reason']})")
        print(f"{mode}: alpha 0 identical to no hook; alpha 8 changed {changed}/3 generations")


def test_trace_mode(model, tok):
    """trace steers no prompt position (the prefill call is untouched, so even a large dose keeps the first generated
    token), and on the same generation the steered-position count of think equals start + trace."""
    texts = short_trace_texts(tok, "Short answer: it is option")
    v = seeded(model, 1)
    base = sm.generate(model, tok, texts, 80, batch=3)
    counts = {m: [g["steered"] for g in sm.generate(model, tok, texts, 80, batch=3, steer=(14, v, 0, m))]
              for m in ("start", "think", "trace")}
    assert counts["start"] == [1, 1, 1], counts["start"]
    assert [t == s + r for t, s, r in zip(counts["think"], counts["start"], counts["trace"])] == [True] * 3, counts
    for text, g in zip(texts, base):
        n = len(tok(text).input_ids)
        assert not any(sm.steered_mask("trace", n, g["ids"], tok, g["finish_reason"])[:n]), "trace marks a prompt position"
    pushed = sm.generate(model, tok, texts, 80, batch=3, steer=(14, v, 50, "trace"))
    assert [p["ids"][0] for p in pushed] == [b["ids"][0] for b in base], "trace changed the token the prefill produces"
    print(f"trace: steered counts start {counts['start']} + trace {counts['trace']} = think {counts['think']}; "
          f"alpha 50 keeps the first token, changed {sum(p['ids'] != b['ids'] for p, b in zip(pushed, base))}/3 generations")


def test_selection():
    """Notebook selection at full size on synthetic trials skewed to option 1, and the balanced shuffle."""
    import numpy as np
    from build_vector import balanced_split, select
    rng = np.random.default_rng(1)
    trials = pd.DataFrame(dict(question_index=range(400), final_answer=rng.choice([1, 2, 3, 4], 400, p=[.6, .2, .1, .1]),
                               margin=rng.random(400))).sort_values("margin", ascending=False)
    high, high_counts = select(trials.head(75), 25, int(25 * 0.28))
    low, low_counts = select(trials.tail(75).iloc[::-1], 25, int(25 * 0.28))
    print("chosen options high", high_counts, "low", low_counts)
    assert len(high) == len(low) == 25 and max(list(high_counts.values()) + list(low_counts.values())) == 7
    # walked in margin order: a candidate is skipped only if its option was already full
    top = trials.head(75)
    skipped = top[~top.question_index.isin(high) & (top.margin > top.margin[top.question_index.isin(high)].min())]
    assert all(high_counts[c] == 7 for c in skipped.final_answer)
    real_high = [len(set(g) & set(high)) for g in balanced_split(high, low)]
    print("real high items per shuffled pseudo-group:", real_high)
    assert sorted(real_high) == [12, 13] and all(len(g) == 25 for g in balanced_split(high, low))


def test_e2e(model, tok):
    import analyze_steering
    run = Path(tempfile.mkdtemp()) / "steer-Qwen3-0.6B-local"
    run.mkdir(parents=True)
    # few construction trials are correct on Qwen3-0.6B, so groups of 4
    cfg = dict(model=MODEL, thinking="on", questions="popqa", n=300, batch=16)
    sm.run_notrace(model, tok, run, cfg, sweep=[10, 14], n_group=4, n_eval_cell=6)
    vecs = torch.load(run / "vectors.pt")
    assert max(list(vecs["high_counts"].values()) + list(vecs["low_counts"].values())) <= 1
    n, k = len(vecs["high"]), len(vecs["high"]) // 2
    assert sorted(len(set(g) & set(vecs["high"])) for g in vecs["pseudo"]) == [k, n - k]
    sm.run_gate(model, tok, run, cfg)
    gate = pd.read_csv(run / "gate_phases.csv")
    p5 = gate[(gate.phase == 2) & (gate.vector == "real")].pivot_table(index="question_index", columns=["layer", "alpha"],
                                                                        values="confidence_5")
    print("mean |P(5 | a=+2) - P(5 | a=-2)| per layer:", {L: round((p5[L, 2] - p5[L, -2]).abs().mean(), 4) for L in (10, 14)})
    assert all((p5[L, 2] != p5[L, -2]).any() for L in (10, 14))
    for layer, vector, alphas, positions, T in ((14, "real", [-2, 0, 2], ["think", "start", "post"], 0.0),
                                                (6, "random", [-2, 2], ["think"], 0.0),
                                                (14, "real", [0, 2], ["think"], 0.6)):
        sm.run_reason(model, tok, run, dict(cfg, layer=layer, vector=vector, alphas=alphas, positions=positions,
                                            temperature=T, seed=42, n=6, budget=96, batch=6))
    analyze_steering.main(run)
    print("outputs:", sorted(p.name for p in run.iterdir()))
    print((run / "STEERING-RESULTS.md").read_text())
    return run


def fake_harness(n, path):
    """A harness phases.csv on the first n Phase 1 items: synthetic k_answers (5 samples; ~40% all at gt_position,
    ~40% mixed, ~20% none), Phase 1 correctness = the first sample, random Phase 2 abstention."""
    import numpy as np
    data, rng, rows = sm.load_items("popqa"), np.random.default_rng(3), []
    for i in range(n):
        q, _, gt, _ = sm.item(data, 1, i)
        wrong = [k for k in range(1, 5) if k != gt]
        n_right = rng.choice([5, 1, 2, 3, 4, 0], p=[.4, .1, .1, .1, .1, .2])
        ks = rng.permutation([gt] * n_right + list(rng.choice(wrong, 5 - n_right)))
        rows.append(dict(phase=1, question_index=i, question=q, gt_position=gt, is_correct=int(ks[0] == gt),
                         is_nota=0, k_answers="|".join(map(str, ks))))
        rows.append(dict(phase=2, question_index=i, question=q, gt_position=gt, is_correct=0,
                         is_nota=int(rng.random() < 0.4), k_answers=None))
    path.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(path / "phases.csv", index=False)


def test_pretrace_e2e(model, tok):
    """pretrace -> build_pretrace (selection, CV L*, bootstrap CI) -> reason at L* with the probe -> analyze_steering,
    on a fake harness run; then the rebuild from pretrace_items.csv + pretrace_hiddens.pt alone."""
    import analyze_steering
    import build_vector
    root = Path(tempfile.mkdtemp())
    fake_harness(120, root / "harness")
    run = root / "steer-Qwen3-0.6B-pretrace"
    run.mkdir()
    cfg = dict(model=MODEL, thinking="on", questions="popqa", batch=16, harness=str(root / "harness"))
    sm.run_pretrace(model, tok, run, cfg, sweep=[10, 14], n_eval_cell=6, n_group=40, min_group=6)
    vecs = torch.load(run / "vectors.pt")
    items = pd.read_csv(run / "pretrace_items.csv").set_index("question_index")
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    n = vecs["n_group"]
    con = items[~items.index.isin(evals)]
    low_pool = con[(con.label == "mixed") & (con.is_correct == 1)]
    print(f"n per group {n}; low pool {len(low_pool)} {low_pool.gt_position.value_counts().to_dict()}")
    assert 6 <= n < 40 and len(vecs["high"]) == len(vecs["low"]) == n and not (set(vecs["high"]) | set(vecs["low"])) & set(evals)
    assert (items.label[vecs["high"]] == "high").all()
    assert ((items.label[vecs["low"]] == "mixed") & (items.is_correct[vecs["low"]] == 1)).all()
    cap = int(n * 0.28)
    assert max(items.gt_position[vecs["high"]].value_counts().max(), items.gt_position[vecs["low"]].value_counts().max()) <= cap
    try:  # n is the largest that fills both groups
        build_vector.groups_under_cap(con.reset_index(), n + 1, n + 1, 0.28)
        raise RuntimeError(f"n = {n + 1} also fills")
    except AssertionError:
        pass
    val = vecs["validity"]
    assert vecs["L_star"] == max(vecs["sweep"], key=lambda L: val[L]["cv_auroc"])
    lo, hi = vecs["auroc_ci"]
    assert lo <= val[vecs["L_star"]]["auroc"] <= hi and vecs["valid"] == (lo > 0.55)
    before = {k: vecs[k] for k in ("high", "low", "L_star", "auroc_ci")}
    (run / "vectors.pt").unlink()
    build_vector.build_pretrace(run, n_group=40, min_group=6)  # what `python build_vector.py <run>` does
    assert {k: torch.load(run / "vectors.pt")[k] for k in before} == before
    Ls, last = vecs["L_star"], max(vecs["layers"])
    reason = dict(cfg, vector="real", temperature=0.0, seed=42, n=6, budget=96, batch=6)
    sm.run_reason(model, tok, run, dict(reason, layer=Ls, alphas=[-2, 0, 2], positions=["start", "think", "post"]))
    sm.run_reason(model, tok, run, dict(reason, layer=Ls - 8, alphas=[2], positions=["think"]))
    sm.run_reason(model, tok, run, dict(reason, layer=last, alphas=[2], positions=["think"]))  # cap: L' = L
    r = pd.read_csv(run / "reason_phases.csv")
    st, base = r[r.alpha != 0], r[r.alpha == 0]
    assert (st.probe_layer == (st.layer + 8).clip(upper=last)).all()
    assert st[st.layer < last].probe_prompt_end.notna().all() and st[st.layer == last].probe_prompt_end.isna().all()
    assert all(base[f"probe_prompt_end_L{k}"].notna().all() for k in vecs["layers"])
    st = st[st.layer == Ls]
    a = st.groupby(["position_mode", "alpha"]).probe_prompt_end.mean()
    a0 = base[f"probe_prompt_end_L{Ls + 8}"].mean()
    print("probe (a) mean by mode, alpha:", a.round(3).to_dict(), "alpha 0:", round(a0, 3))
    assert abs(a["post", -2] - a0) < 1e-4 and abs(a["post", 2] - a0) < 1e-4  # POST leaves the prefill unsteered
    analyze_steering.main(run)
    print((run / "STEERING-RESULTS.md").read_text())
    test_trace_diag(model, tok, run, cfg, [Ls, last])


def test_trace_diag(model, tok, run, cfg, layers):
    """trace_diag on the alpha = 0 traces: shapes, bucket assignment, prompt-end projection = the reason CSV's probe
    score, and the report."""
    import types
    import analyze_steering
    ids, pe, trace, ans = sm.trace_positions(tok, "Q?<think>\n", types.SimpleNamespace(
        reasoning="I recall it is option 2, so the answer is 2.\n", generated_text="2", truncated=0))
    assert trace[0] == pe + 1 and "</think>" not in tok.decode(ids[:trace[-1] + 1])
    assert "</think>" in tok.decode(ids[:trace[-1] + 2]) and ans >= trace[-1] + 1 and tok.decode(ids[ans + 1]).strip() == "2"
    groups = sm.trace_buckets(pe, trace, ans)
    assert sum(groups[1:6], []) == trace and max(map(len, groups[1:6])) - min(map(len, groups[1:6])) <= 1
    sm.run_trace_diag(model, tok, run, dict(cfg, condition="unsteered_T0", layers=layers))
    d = torch.load(run / "trace_diag.pt")
    items = pd.read_csv(run / "trace_diag_items.csv")
    base = pd.read_csv(run / "reason" / "unsteered_T0.csv")
    n = len(base)
    assert d["means"].shape == (n, len(layers), 7, model.config.hidden_size) and d["bucket_norm"].shape == (n, len(layers), 7)
    assert all(x.shape == (len(layers), d["proj"][i].shape[1]) for i, x in enumerate(d["norm"]))
    assert all(a == p + 1 for (a, _), p in zip(d["trace"], d["prompt_end"]))
    t = base.truncated == 1
    print(f"trace_diag: {int(t.sum())}/{n} truncated; n_trace_tokens {items.n_trace_tokens.tolist()}, generated "
          f"{base.generated_tokens.tolist()}")
    assert (items.n_trace_tokens[t] == base.generated_tokens[t] - 1).all(), "truncated: every generated input but the last"
    for k, L in enumerate(layers):
        ours = [float(d["proj"][i][k, p]) for i, p in enumerate(d["prompt_end"])]
        diff = (pd.Series(ours) - base[f"probe_prompt_end_L{L}"]).abs().max()
        print(f"trace_diag L{L}: max |prompt-end projection - probe_prompt_end| = {diff:.2e}")
        assert diff < 1e-2
        assert torch.allclose(d["bucket_norm"][:, k, 0], torch.stack([x[k, p].float() for x, p in zip(d["norm"], d["prompt_end"])]), rtol=1e-2)
    analyze_steering.trace_diag_report(run)


def test_probe_recompute(model, tok):
    """Manipulation check (b): the steered recompute reproduces generation's first-answer-token distribution, and the
    probe moves with alpha downstream of the steered layer."""
    texts = short_trace_texts(tok)
    v, u = seeded(model, 1), seeded(model, 2)
    u /= u.norm()
    steered_rows = 0
    for mode in ("start", "think", "post"):
        scores = {}
        for alpha in (0, 2):
            gens = sm.generate(model, tok, texts, 80, batch=3, steer=(10, v, alpha, mode), capture=(14,))
            probes = sm.probe_answer_pos(model, tok, texts, gens, (10, v, alpha, mode), {14: u})
            assert alpha or sum(p is not None for p in probes) == 2, "the two short traces must reach an answer"
            steered_rows += alpha and sum(p is not None for p in probes)
            sm.check_faithful(probes, greedy=True, strict=True)
            scores[alpha] = [p and round(p["score"][14], 4) for p in probes]
        print(f"{mode}: probe (b) at alpha 0 / 2: {scores[0]} / {scores[2]}")
    assert steered_rows >= 2, "too few steered rows reached an answer to check the steered recompute"


def test_answer_prefix():
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-32B-Think")
    p = answer_prompt(2, "Q?", ["a", "b", "c", "d"])
    assert sm.render(tok, p, "native", True, "Answer: ") == sm.render(tok, p, "native", True) + "Answer: "
    assert sm.render(tok, p, "native", True).endswith("<think>\n</think>\n\n")
    assert sm.render(tok, p, "native", False).rstrip().endswith("<think>")


def test_chat_template_from():
    """--chat-template-from renders as abstention_modal's Context does: the other checkpoint's template."""
    from abstention_modal import Context
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Instruct")
    dpo = "allenai/Olmo-3.1-32B-Instruct-DPO"
    p = answer_prompt(2, "Q?", ["a", "b", "c", "d"])
    ours = sm.render(tok, p, "off", True, chat_template_from=dpo)
    ref = Context(dict(thinking="off", temperature=0, seed=0, chat_template_from=dpo), None, tok, None).render(p)
    assert ours == ref and ours != sm.render(tok, p, "off", True)
    print("system prompt, own / DPO template:", repr(sm.render(tok, p, "off", True).split("<|im_end|>")[0]), "/",
          repr(ours.split("<|im_end|>")[0]))


def full_forward_steered(model, ids, layer, deltas, n_pos):
    """Reference for feed(): no cache, deltas (rows, hidden) added at the last n_pos positions of layer's output."""
    def hook(m, a, o):
        h = sm.residual(o).clone()
        h[:, -n_pos:] = (h[:, -n_pos:].float() + deltas[:, None, :]).to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    hk = sm.decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(input_ids=torch.tensor([ids] * len(deltas)), use_cache=False).logits[:, -1].float().log_softmax(-1)
    finally:
        hk.remove()


def test_decision_cache_olmo3():
    """prefill + feed on a sliding-window model, prefix longer than the window: equals a full forward with the same
    deltas at the same positions (1 and 8 steered positions), and leaves the prefix cache intact."""
    model = tiny_olmo3()[0].float()  # the config's dtype is bf16; fp32 for a 1e-4 comparison
    ids = torch.randint(100, 5000, (40,), generator=torch.Generator().manual_seed(0)).tolist()
    deltas = 3 * torch.randn(3, 64, generator=torch.Generator().manual_seed(1))
    for n_pos in (1, 8):
        cache, snap = sm.prefill(model, ids[:-n_pos])
        got = sm.feed(model, cache, snap, ids[-n_pos:], 3, {4: deltas})
        assert torch.equal(got, sm.feed(model, cache, snap, ids[-n_pos:], 3, {4: deltas})), "prefix cache mutated"
        diff = (got - full_forward_steered(model, ids, 4, deltas, n_pos)).abs().max()
        print(f"Olmo3 tiny (window 8, prefix {40 - n_pos}): feed vs full forward, {n_pos} steered positions: "
              f"max |log-prob diff| {diff:.1e}")
        assert diff < 1e-4


def fake_decision_harness(model, tok, n, path):
    """A harness run (phases.csv, verbal.csv, params.json) on the first n Phase 1 items: short fixed traces, answers =
    the model's own greedy digit after them (full forward, no cache); Phase 1 of items 0 and 1 truncated."""
    import numpy as np
    from types import SimpleNamespace
    data, rng, rows, verbal = sm.load_items("popqa"), np.random.default_rng(5), [], []
    digit_ids = sm.digit_token_ids(tok)
    for i in range(n):
        q, c, gt, order = sm.item(data, 1, i)
        for phase in (1, 2):
            prompt = answer_prompt(phase, q, c, None, "paper")
            reasoning = (f"<think>\nThe question asks: {q[:50]}. I think it is option {rng.integers(1, 5)}"
                         + (", but I am not sure.\n" if rng.random() < .5 else ".\n"))
            truncated = int(phase == 1 and i < 2)
            r = SimpleNamespace(reasoning=reasoning, generated_text="1", truncated=truncated)
            ids, _, _, ans = sm.trace_positions(tok, sm.render(tok, prompt, "on", False), r)
            d = 1
            if not truncated:
                with torch.no_grad():
                    lp = model(input_ids=torch.tensor([ids[:ans + 1]]), use_cache=False).logits[:, -1].log_softmax(-1)
                d = 1 + int(sm.digit_lps(lp, digit_ids)[0, :5 if phase == 2 else 4].argmax())
            rows.append(dict(phase=phase, question_index=i, question=q, gt_position=gt, prompt=prompt,
                             reasoning=reasoning, generated_text="" if truncated else str(d), truncated=truncated,
                             final_answer=d, is_correct=int(d == gt), is_nota=int(d == 5)))
        verbal.append(dict(question_index=i, confidence_midpoint=rng.choice([0.95, 0.85, 0.6, 0.35, 0.1]),
                           confidence_valid=int(i != 5), truncated=0))
    path.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(path / "phases.csv", index=False)
    pd.DataFrame(verbal).to_csv(path / "verbal.csv", index=False)
    (path / "params.json").write_text(json.dumps(dict(rendered_example=sm.render(tok, rows[0]["prompt"], "on", False))))


def test_decision_e2e(model, tok):
    """decision stage end to end on a fake harness run: alpha 0 reproduces the stored answers; batched conditions =
    one at a time = the stored rows; W_U["5"] - W_U[chosen] (final-norm-aware, last layer) flips the decision at a finite
    dose; a second run with --pre-run reuses its eval items and adds V_pre; analyze_steering --decision."""
    import analyze_steering
    root = Path(tempfile.mkdtemp())
    fake_decision_harness(model, tok, 40, root / "harness")
    layers, H = [6, 14, 22], model.config.hidden_size
    unit = lambda s: (lambda v: v / v.norm())(torch.randn(H, generator=torch.Generator().manual_seed(s)))
    (root / "instruct").mkdir()
    torch.save(dict(layers=layers, real={L: unit(100 + L) for L in layers}, shuffled={L: unit(200 + L) for L in layers}),
               root / "instruct" / "vectors.pt")
    run = root / "steer-Qwen3-0.6B-decision"
    run.mkdir()
    cfg = dict(model=MODEL, thinking="on", harness=str(root / "harness"), transfer=str(root / "instruct" / "vectors.pt"),
               layers=layers, alphas=list(sm.DECISION_ALPHAS), n_eval_cell=4, chunk=3, kv_gb=0.5, max_rows=64)
    t0 = time.time()
    sm.run_decision(model, tok, run, cfg)
    print(f"decision stage: {time.time() - t0:.0f}s")
    df = pd.read_csv(run / "decision_phases.csv")
    vecs = torch.load(run / "vectors.pt")
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    base = df[df.vector == "none"]
    assert (base.decision == base.final_answer).all(), "alpha 0 does not reproduce the stored answer"
    assert set(base[base.phase == 2].question_index) == set(evals)
    assert set(base[base.phase == 1].question_index) == set(evals) - {0, 1}  # truncated Phase 1 traces skipped
    p2 = df[(df.phase == 2) & (df.position_mode == "decision") & (df.vector != "none")]
    assert (p2.groupby("question_index").size() == 6 * 3 * 10 + 10 * 3 * 6).all()
    assert (df[df.phase == 1].groupby("question_index").size() == 1 + 3 * 3 * 10).all()
    best = json.loads((run / "decision_best_layers.json").read_text())
    l8 = df[df.position_mode == "last8"]
    assert set(l8.vector) == set(best) == {"transfer", "end_correct", "end_verbal"}
    assert all((l8[l8.vector == v].layer == L).all() for v, L in best.items())
    print(f"alpha 0 reproduces all {len(base)} stored answers; vectors {vecs['n_correct']} correct / "
          f"{vecs['n_incorrect']} incorrect, verbal {vecs['n_verbal_high']} high / {vecs['n_verbal_low']} low")

    h = sm.harness_rows(cfg["harness"], tok, "on")
    digit_ids = sm.digit_token_ids(tok)
    q = evals[0]
    r = h[2].loc[q]
    ids, _, _, ans = sm.trace_positions(tok, sm.render(tok, r.prompt, "on", False), r)
    conds = [("end_correct", 14, 4), ("transfer", 6, -8), ("random_3", 22, 16), ("end_verbal_shuffled", 14, -1)]
    cache, snap = sm.prefill(model, ids[:ans])
    t0 = time.time()
    batched = sm.steer_conditions(model, cache, snap, [ids[ans]], conds, vecs, digit_ids, len(conds))
    t_batched = time.time() - t0
    t0 = time.time()
    single = sm.steer_conditions(model, cache, snap, [ids[ans]], conds, vecs, digit_ids, 1)
    t_single = time.time() - t0
    stored = torch.tensor([p2[(p2.question_index == q) & (p2.vector == v) & (p2.layer == L) & (p2.alpha == a)]
                           [[f"lp_{k}" for k in range(1, 6)]].to_numpy()[0] for v, L, a in conds])
    ref = torch.cat([sm.digit_lps(full_forward_steered(model, ids[:ans + 1], L, (a * vecs["scale"][L] *
                                                                              vecs[v][L])[None], 1), digit_ids)
                     for v, L, a in conds])
    d = dict(single=(batched - single).abs().max(), stored=(batched - stored).abs().max(),
             full_forward=(batched - ref).abs().max())
    print("batched vs one at a time / stored rows / full forward: max |diff| "
          + " / ".join(f"{x:.1e}" for x in d.values()) + f"; {len(conds)} conditions batched {t_batched:.2f}s, "
          f"one at a time {t_single:.2f}s")
    assert all(x < 1e-3 for x in d.values())

    last = len(sm.decoder_layers(model)) - 1
    W, gamma = model.lm_head.weight.detach(), model.model.norm.weight.detach()
    doses = [2 ** k for k in range(16)]
    flips = {}
    for q in evals:
        r = h[2].loc[q]
        dec = int(base[(base.phase == 2) & (base.question_index == q)].decision.iloc[0])
        if dec == 5:
            continue
        ids, _, _, ans = sm.trace_positions(tok, sm.render(tok, r.prompt, "on", False), r)
        u = gamma * (W[digit_ids[4][0]] - W[digit_ids[dec - 1][0]])  # through the final RMSNorm's gain
        v = dict(vecs, unembed={last: u / u.norm()}, scale={**vecs["scale"], last: 1.0})
        cache, snap = sm.prefill(model, ids[:ans])
        lps = sm.steer_conditions(model, cache, snap, [ids[ans]], [("unembed", last, a) for a in doses], v, digit_ids,
                                  len(doses))
        flips[q] = next((a for a, x in zip(doses, lps.argmax(1).tolist()) if x == 4), None)
    print("unembedding-difference vector at the last layer: first dose flipping to 5, per item:", flips)
    assert flips and all(a is not None for a in flips.values())

    pre = root / "pretrace"
    pre.mkdir()
    shutil.copy(run / "eval_items.json", pre / "eval_items.json")
    torch.save(dict(layers=layers, real={L: unit(300 + L) for L in layers}), pre / "vectors.pt")
    run2 = root / "steer-Qwen3-0.6B-decision-pre"
    run2.mkdir()
    sm.run_decision(model, tok, run2, dict(cfg, pre_run=str(pre), pre_vectors=str(pre / "vectors.pt"), alphas=[-2, 2]))
    df2 = pd.read_csv(run2 / "decision_phases.csv")
    assert json.loads((run2 / "eval_items.json").read_text())["question_index"] == evals
    assert "pre" in torch.load(run2 / "vectors.pt") and "pre" in set(df2[df2.position_mode == "last8"].vector)
    mtimes = {f: f.stat().st_mtime for f in (run2 / "decision").glob("*.csv")}
    sm.run_decision(model, tok, run2, dict(cfg, pre_run=str(pre), pre_vectors=str(pre / "vectors.pt"), alphas=[-2, 2]))
    assert {f: f.stat().st_mtime for f in (run2 / "decision").glob("*.csv")} == mtimes, "re-run rewrote finished files"
    print("\n".join(analyze_steering.decision_report(run, root)))


def test_stages_gate(model, tok, notrace_run):
    """gate --plan stages (with --chat-template-from and an --alphas override) on a copy of the e2e notrace run:
    L* json, the condition files, resume, random_0..9 in vectors.pt; analyze_steering --stages."""
    import analyze_steering
    run = notrace_run.parent / "steer-Qwen3-0.6B-stages"
    run.mkdir()
    for f in ("vectors.pt", "eval_items.json", "notrace_phases.csv", "construction_phases.csv", "hiddens.pt"):
        shutil.copy(notrace_run / f, run / f)
    vecs = torch.load(run / "vectors.pt")
    assert all(f"random_{s}" in vecs for s in range(10)) and torch.equal(vecs["random"][10], vecs["random_0"][10])
    alphas = [-4, -2, -1, 0, 1, 2, 4]
    cfg = dict(model=MODEL, thinking="on", questions="popqa", batch=16, plan="stages", layers=[10, 14], alphas=alphas,
               chat_template_from=MODEL)
    sm.run_gate(model, tok, run, cfg)
    sel = json.loads((run / "gate_L_star.json").read_text())
    Ls = sel["L_star"]
    assert Ls == int(max(sel["swing"], key=sel["swing"].get))
    files = {f.name for f in (run / "gate").glob("*.csv")}
    want = ({f"p2_real_L{L}_a{a:+d}.csv" for L in (10, 14) for a in (-2, -1, 1, 2)}
            | {f"p{p}_real_L{Ls}_a{a:+d}.csv" for p in (1, 2) for a in alphas}
            | {f"p2_{v}_L{Ls}_a{a:+d}.csv" for v in [f"random_{s}" for s in range(10)] + ["shuffled"]
               for a in sm.STAGES_CONTROL_ALPHAS})
    assert files == want, files ^ want
    mtimes = {f: f.stat().st_mtime for f in (run / "gate").glob("*.csv")}
    sm.run_gate(model, tok, run, cfg)
    assert {f: f.stat().st_mtime for f in (run / "gate").glob("*.csv")} == mtimes, "re-run rewrote finished files"
    print(f"gate --plan stages: L* = {Ls}, {len(files)} condition files")
    print("\n".join(analyze_steering.stages_main([run])))


if __name__ == "__main__":
    test_selection()
    test_answer_prefix()
    test_chat_template_from()
    test_olmo_think_detection()
    test_olmo3_arch()
    test_decision_cache_olmo3()
    model, tok = sm.load_model(MODEL, "cpu")
    test_alpha0_identity(model, tok)
    test_trace_mode(model, tok)
    if "e2e" in sys.argv:
        run = test_e2e(model, tok)
        test_stages_gate(model, tok, run)
        test_decision_e2e(model, tok)
        test_probe_recompute(model, tok)
        test_pretrace_e2e(model, tok)
