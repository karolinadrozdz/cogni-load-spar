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


def test_paradigm_tokens_olmo():
    """Tokenizer only: the paradigm stage's layout-a texts (paper prompts, built here from the helpers) for the first row
    of paradigm-olmo-full (same items / traces as the paper-prompt rerun), and its positions on them."""
    from prompts import commit_prompt, paper_confidence_prompt, previous_answer_prompt, probe_text, render, set_format
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Think")
    set_format(tok)
    src = Path(__file__).parent / "results" / "paradigm-olmo-full"
    cols = ["question", "trace"] + [f"choice_{k}_arranged" for k in (1, 2, 3, 4)]
    r = pd.read_csv(src / "paradigm.csv", dtype={c: str for c in cols}).sort_values("question_index").iloc[0]
    ch, ans = [r[f"choice_{k}_arranged"] for k in (1, 2, 3, 4)], str(int(float(r["p1_answer"])))
    want = {k: probe_text(render(tok, f(r["question"], ch, ans), "native"), r["trace"])
            for k, f in (("commit", commit_prompt), ("conf", paper_confidence_prompt), ("pa", previous_answer_prompt))}
    texts = sm.paradigm_texts(tok, r, "native")
    assert texts["commit"][1] == want["commit"] and texts["conf"][1] == want["conf"] + sm.CONF_PREFIX
    assert texts["pa"][1] == want["pa"] and want["commit"].startswith(want["pa"].split(f"Your previous answer: {ans}")[0])
    item = sm.paradigm_item(tok, r, "native")
    dec = lambda k, i: tok.decode([int(item[k]["ids"][i])])
    for k in ("commit", "conf", "pa"):
        p = item[k]
        start = tok(texts[k][1], return_offsets_mapping=True).offset_mapping[p["t0"]][0]
        assert start == len(texts[k][0]), "trace starts right after the rendered prompt (which ends in <think>)"
        assert dec(k, p["t0"] - 1) == ">" and [dec(k, p["t1"] - 2), dec(k, p["t1"] - 1), dec(k, p["t1"])] == \
            ["</", "think", ">\n\n"]
        assert p["t1"] - p["t0"] == item["commit"]["t1"] - item["commit"]["t0"]
    assert item["commit"]["t1"] == item["commit"]["dec"] and dec("commit", -1) == ">\n\n"
    assert item["pa"]["t1"] == item["pa"]["dec"] and dec("pa", -1) == ">\n\n" and texts["pa"][1].endswith("</think>\n\n")
    assert f"Your previous answer: {ans}<|im_end|>" in texts["pa"][0] and "Decision" not in texts["pa"][0]
    assert [dec("conf", i) for i in range(item["conf"]["t1"], item["conf"]["dec"] + 1)] == \
        [">\n\n", "**", "Conf", "idence", "**:"]
    ids = sm.class_ids(tok)
    assert len(set(ids)) == 10 and [sm.single_id(tok, "A"), sm.single_id(tok, "B")] == [32, 33]
    print(f"Olmo paradigm texts (paper prompts) built; trace {item['commit']['t1'] - item['commit']['t0']} tokens "
          f"[{item['commit']['t0']}, {item['commit']['t1']}); V_pa text {len(item['pa']['ids'])} tokens, ends "
          f"{texts['pa'][1][-60:]!r}; class ids {ids} = {[tok.decode([i]) for i in ids]}")


def test_feed_weighted_olmo3():
    """feed_weighted on a sliding-window model with a chunk longer than the window and per-position weights equals
    a full forward with the same weighted hook; the prefix cache is left intact."""
    model = tiny_olmo3()[0].float()
    ids = torch.randint(100, 5000, (40,), generator=torch.Generator().manual_seed(0))
    g = torch.Generator().manual_seed(1)
    for P in (5, 10):  # prefix shorter / longer than the window
        w, v = torch.randn(3, 40 - P, generator=g), torch.randn(3, 64, generator=g)
        w[:, 5:9] = 0
        cache, snap = sm.prefill(model, ids[:P].tolist())
        got = sm.feed_weighted(model, cache, snap, ids[P:], 3, {4: (w, v)})
        assert torch.equal(got, sm.feed_weighted(model, cache, snap, ids[P:], 3, {4: (w, v)})), "prefix cache mutated"
        full_w = torch.cat([torch.zeros(3, P), w], 1)
        with sm.hooked(model, [(4, sm.weighted_hook(full_w, v))]), torch.no_grad():
            ref = model(input_ids=ids[None].expand(3, -1), use_cache=False).logits[:, -1].float().log_softmax(-1)
        diff = (got - ref).abs().max()
        print(f"Olmo3 tiny (window 8): feed_weighted, prefix {P} + chunk {40 - P} vs full forward: max |log-prob diff| "
              f"{diff:.1e}")
        assert diff < 1e-4


PARADIGM_TEST = dict(cap=[4, 16, 20, 24], fifth_layers=[4, 16, 24], step1_layers=[16, 20, 24], step2_layer=24,
                     step2_other_layers=[16, 20], n_eval_cell=2, n_group=3, max_choice=0.34, chunk=2)


def fake_paradigm_source(model, tok, n, path):
    """paradigm.csv + params.json like paradigm-olmo-full, on the first n PopQA Phase 1 items with short synthetic
    traces; stored logprob_A/B and confidence class = a plain full forward of the same texts. Items 0-2 wrong in
    Phase 1, item 1 truncated."""
    import numpy as np
    from prompts import CONFIDENCE_CLASSES
    data, rng, rows = sm.load_items("popqa"), np.random.default_rng(7), []
    ab, cls = [sm.single_id(tok, "A"), sm.single_id(tok, "B")], sm.class_ids(tok)
    names = list(CONFIDENCE_CLASSES)
    for i in range(n):
        q, c, gt, _ = sm.item(data, 1, i)
        ans = gt if i >= 3 else 1 + gt % 4
        trace = (f"The question asks: {q[:40 + 7 * i]}. " + "Let me think about each option in turn. " * (i % 3)
                 + f"I am {'fairly sure' if rng.random() < .5 else 'not sure'} it is option {ans}.")
        r = dict(question_index=i, question=q, **{f"choice_{k + 1}_arranged": c[k] for k in range(4)}, gt_position=gt,
                 layout="a", p1_answer=ans, is_correct=int(ans == gt), p1_truncated=int(i == 1), trace=trace)
        texts = sm.paradigm_texts(tok, r, "native")
        with torch.no_grad():
            lp = {k: model(input_ids=torch.tensor([tok(t).input_ids]), use_cache=False).logits[0, -1].log_softmax(-1)
                  for k, (_, t) in texts.items()}
        name = names[int(lp["conf"][cls].argmax())]
        rows.append(dict(r, logprob_A=float(lp["commit"][ab[0]]), logprob_B=float(lp["commit"][ab[1]]),
                         confidence_class=name, confidence_midpoint=sum(CONFIDENCE_CLASSES[name]) / 2))
        if i == 0:
            ex = dict(p2=texts["commit"][1], p1b=texts["conf"][1].removesuffix(sm.CONF_PREFIX))
    path.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(path / "paradigm.csv", index=False)
    (path / "params.json").write_text(json.dumps(dict(model=MODEL, revision=None, thinking="native",
                                                      rendered_examples=dict(a=ex))))


def test_paradigm(model, tok):
    """paradigm stage on a fake 12-item source (Steps 0-3, resume), then: (1) alpha 0 through the cached path = the
    stored full-forward logit_B; (2) the unembedding difference B - A at the decision position raises logit_B
    monotonically; (3) trace / fifth modes add only at their positions, downstream changes start at the first steered
    position, and the cached path equals a full forward with the same weights; analyze_steering --paradigm."""
    import analyze_steering
    root = Path(tempfile.mkdtemp())
    fake_paradigm_source(model, tok, 12, root / "source")
    H = model.config.hidden_size
    torch.save(dict(real={L: torch.randn(H, generator=torch.Generator().manual_seed(L)) for L in range(0, 28, 4)}),
               root / "transfer.pt")
    run = root / "steer-Qwen3-0.6B-paradigm"
    run.mkdir()
    cfg = dict(PARADIGM_TEST, model=MODEL, source=str(root / "source"), transfer=str(root / "transfer.pt"), steps="0,1,2,3,4",
               kv_gb=0.05, max_rows=64, shard="", limit=0)
    t0 = time.time()
    sm.run_paradigm(model, tok, run, cfg)
    print(f"paradigm stage, steps 0-3 on 12 items: {time.time() - t0:.0f}s")
    files = sorted(f.name for f in (run / "paradigm").glob("*.csv"))
    n23 = len(sm.step23_conds(PARADIGM_TEST))
    assert len(files) == 2 + n23, (len(files), n23)
    mtimes = {f: f.stat().st_mtime for f in (run / "paradigm").glob("*.csv")}
    sm.run_paradigm(model, tok, run, cfg)
    assert {f: f.stat().st_mtime for f in (run / "paradigm").glob("*.csv")} == mtimes, "re-run rewrote finished files"
    gone = sorted((run / "paradigm").glob("step2_*.csv"))[:3]
    for f in gone:
        f.unlink()
    sm.run_paradigm(model, tok, run, dict(cfg, steps="2", limit=2))
    assert sum(f.exists() for f in gone) == 2, "--limit 2 should redo exactly two missing conditions"
    sm.run_paradigm(model, tok, run, dict(cfg, steps="2"))
    z2 = run / "paradigm" / "step2_none_trace_L24_a+0.csv"
    other = run / "paradigm" / f"{sm.cond_name(sm.step23_conds(PARADIGM_TEST)[3])}.csv"  # in shard 1/2
    z2.unlink(), other.unlink()
    sm.run_paradigm(model, tok, run, dict(cfg, steps="2", limit=1, shard="1/2"))
    assert z2.exists(), "a limited / sharded run touching Step 2 must write its missing alpha 0 file"
    sm.run_paradigm(model, tok, run, dict(cfg, steps="2"))
    assert other.exists()

    src = pd.read_csv(root / "source" / "paradigm.csv").set_index("question_index", drop=False)
    uc = pd.read_csv(run / "paradigm_unsteered_commit.csv")
    uf = pd.read_csv(run / "paradigm_unsteered_conf.csv")
    assert (uc.logit_B - uc.stored_logit_B).abs().max() < 1e-3
    vecs = torch.load(run / "vectors.pt")
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    hid = torch.load(run / "paradigm_hiddens.pt")
    assert all(hid[k].dtype == torch.bfloat16 for k in ("commit_dec", "conf_dec", "pa_dec", "commit_trace"))

    # (a) cached alpha 0 rows of Steps 1-3 = the full pass
    for step, base, col in (("step1", uc, "logit_B"), ("step2", uc, "logit_B"), ("step3", uf, "C")):
        z = pd.concat(pd.read_csv(f) for f in (run / "paradigm").glob(f"{step}_*.csv"))
        z = z[z.vector == "none"].merge(base[["question_index", col]], on="question_index", suffixes=("", "_full"))
        assert len(z) == (len(evals) if step == "step1" else sum(
            items_t1 > 0 for items_t1 in uc.set_index("question_index").loc[evals].trace_tokens)), (step, len(z))
        d = (z[col] - z[col + "_full"]).abs().max()
        assert d < 1e-4, (step, d)
        print(f"(a) {step}: cached alpha 0 ({len(z)} items) vs full pass: max |{col} diff| {d:.1e}")

    # (b) group selection: 3N window, cap, no top-up, sizes
    import build_vector
    import numpy as np
    fake = pd.DataFrame(dict(question_index=range(40), C=np.linspace(1, 0, 40),
                             final_answer=[1] * 20 + [2, 3, 4, 1] * 5))
    hi, lo, sel = build_vector.paradigm_groups(fake, 10, 0.28)  # window 30, cap 2
    assert sel["cap"] == 2 and sel["window"] == 30 and hi == [0, 1, 20, 21, 22, 24, 25, 26]  # window exhausted at 8
    assert set(lo) <= set(range(10, 40)) - set(hi) and len(lo) <= 10 and not set(hi) & set(lo)
    assert (sel["n_high"], sel["n_low"]) == (len(hi), len(lo)) and all(v <= 2 for v in sel["low_counts"].values())
    assert vecs["n_high"] == len(vecs["high"]) and vecs["n_low"] == len(vecs["low"])
    print(f"(b) groups on fake data: high {hi}, low {lo}, {sel}")

    # (c) V_pa built and steered in Step 1
    s1 = pd.concat(pd.read_csv(f) for f in (run / "paradigm").glob("step1_*.csv"))
    assert "V_pa" in vecs and set(s1[s1.vector == "V_pa"].layer) == set(PARADIGM_TEST["step1_layers"])
    assert len(s1[s1.vector == "V_pa"]) == len(evals) * len(PARADIGM_TEST["step1_layers"]) * len(sm.STEP1_ALPHAS)
    print(f"(c) V_pa in vectors.pt and Step 1 ({(s1.vector == 'V_pa').sum()} rows)")
    keep = [sm.single_id(tok, "A"), sm.single_id(tok, "B")]
    items = {q: sm.paradigm_item(tok, src.loc[q], "native") for q in evals}
    cond = lambda mode, a, L=24, v="V_trace", k=-1: dict(vector=v, layer=L, alpha=a, mode=mode, fifth=k)

    # (1) alpha 0 through the cached path, every mode
    for q in evals:
        lps, _ = sm.steer_item(model, items[q]["commit"], [cond(m, 0) for m in ("trace", "both", "fifth")], vecs,
                               keep, 0.05, 64)
        d0 = sm.steer_item(model, items[q]["commit"], [cond("decision", 0)], vecs, keep, 0.05, 64)[0]
        diff = max((lps[:, 1] - lps[:, 0] - src.loc[q].logprob_B + src.loc[q].logprob_A).abs().max(),
                   float((d0[:, 1] - d0[:, 0] - src.loc[q].logprob_B + src.loc[q].logprob_A).abs().max()))
        assert diff < 1e-3, (q, diff)
    print(f"(1) alpha 0 via the prefix cache reproduces the stored logit_B on {len(evals)} items (< 1e-3)")

    # (2) unembedding difference at the last captured layer
    L = PARADIGM_TEST["cap"][-1]
    W, gamma = model.lm_head.weight.detach(), model.model.norm.weight.detach()
    u = gamma * (W[keep[1]] - W[keep[0]])
    v2 = dict(vecs, unembed={L: u / u.norm()})
    for q in evals:
        lps, ns = sm.steer_item(model, items[q]["commit"], [cond("decision", a, L, "unembed") for a in (-4, -2, 0, 2, 4)],
                                v2, keep, 0.05, 64)
        lb = (lps[:, 1] - lps[:, 0]).tolist()
        assert ns == [1] * 5 and all(b > a for a, b in zip(lb, lb[1:])), lb
    print(f"(2) unembedding B - A at layer {L}, decision position: logit_B over alpha -4..4 on item {q}: "
          f"{[round(x, 3) for x in lb]}")

    # (3) where trace / fifth / both modes add, on both prompts
    q = evals[0]
    for kind in ("commit", "conf"):
        pos = items[q][kind]
        ids, T = pos["ids"], len(pos["ids"])
        k_lp = keep if kind == "commit" else sm.class_ids(tok)
        for c in (cond("trace", 8), cond("fifth", 8, k=2), cond("both", 8)):
            w, n = sm.paradigm_weights(c, pos, vecs, 0, T)
            seen = {}
            cap = lambda tag, l: (l, lambda m, a, o: seen.update({(tag, l): sm.residual(o)[0].clone()}))
            v = vecs["V_trace"][24][None]
            with torch.no_grad():
                with sm.hooked(model, [cap("base", 24), cap("base", 26)]):
                    model(input_ids=ids[None], use_cache=False)
                with sm.hooked(model, [(24, sm.weighted_hook(w[None], v)), cap("st", 24), cap("st", 26)]):
                    ref = model(input_ids=ids[None], use_cache=False).logits[0, -1].log_softmax(-1)[k_lp]
            changed = {l: ((seen["st", l] - seen["base", l]).abs().amax(-1) > 0).nonzero().flatten().tolist()
                       for l in (24, 26)}
            want = (list(range(pos["t0"], pos["t1"])) if c["mode"] != "fifth"
                    else sm.fifths(pos["t0"], pos["t1"])[2].tolist()) + ([pos["dec"]] if c["mode"] == "both" else [])
            assert changed[24] == want and n == len(want), (kind, c["mode"], changed[24], want)
            assert min(changed[26]) == want[0], "downstream change before the first steered position"
            got = sm.steer_item(model, pos, [c], vecs, k_lp, 0.05, 64)[0][0]
            assert (got - ref).abs().max() < 1e-3, (kind, c["mode"], (got - ref).abs().max())
        print(f"(3) {kind}: trace mode adds at exactly [{pos['t0']}, {pos['t1']}) of {T} (not the {T - pos['t1']} "
              f"closing / decision tokens), fifth 2 at its fifth, both adds the decision position; cached = full")
    out = analyze_steering.paradigm_report(run)
    (run / "report.md").write_text("\n".join(out))
    print(f"analyze_steering --paradigm: {len(out)} lines -> {run / 'report.md'}")
    return run


def test_readouts_fp32_head():
    """On a float32 toy model the full-precision readout (fp32_logprobs of the last layer's residual) equals the
    model's own log-probs."""
    model = tiny_olmo3()[0].float()
    ids = torch.randint(100, 5000, (30,), generator=torch.Generator().manual_seed(0))
    w, v = torch.randn(3, 10, generator=torch.Generator().manual_seed(1)), torch.randn(3, 64)
    cache, snap = sm.prefill(model, ids[:20].tolist())
    lp32, std = sm.feed_weighted(model, cache, snap, ids[20:], 3, {4: (w, v)}, fp32=True)
    diff = (lp32 - std).abs().max()
    print(f"fp32 toy model: full-precision vs standard readout, max |log-prob diff| {diff:.1e}")
    assert diff < 1e-5


def test_answer_call_olmo():
    """Real Olmo tokenizer, harness phases.csv and the paradigm run's eval items (read only): answer_items builds the
    decision-stage Phase 1 ids, equal to probe_text's up to t1 (asserted inside), t1 the token holding the '>' of
    </think>, for the 290 complete traces; the 10 truncated are left out."""
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Think")
    res = Path(__file__).parent / "results"
    evals = json.loads((res / "steer-Olmo-3.1-32B-Think-paradigm" / "eval_items.json").read_text())["question_index"]
    harness = res / "olmo32b-popqa-think-rl31-main"
    ans = sm.answer_items(tok, harness, evals, "native")
    h1 = pd.read_csv(harness / "phases.csv").query("phase == 1").set_index("question_index")
    assert len(ans) == 290 and set(evals) - set(ans) == set(q for q in evals if h1.truncated[q]), len(ans)
    for q, (pos, chosen) in ans.items():
        assert ">" in tok.decode([int(pos["ids"][pos["t1"]])]) and pos["t1"] == len(pos["ids"]) - 1
        assert chosen == h1.final_answer[q]
    print(f"answer call on the real tokenizer: {len(ans)} items, decision-stage ids = probe_text ids, t1 holds '>'; "
          f"{len(evals) - len(ans)} truncated excluded")


def fake_readouts_inputs(model, tok, root, n_items, evals):
    """Fake source run, harness run (Phase 1 = the source traces, item 1 truncated; "Okay, " first, as the real
    traces, since the Olmo tokenizer merges "<think>The" across the prompt boundary) and vectors run (vectors.pt,
    eval_items.json, unsteered full-pass csvs) for the readouts plan."""
    from prompts import answer_prompt
    fake_paradigm_source(model, tok, n_items, root / "source")
    src = pd.read_csv(root / "source" / "paradigm.csv")
    rows = [dict(phase=1, question_index=r.question_index, prompt=answer_prompt(
        1, r.question, [r[f"choice_{k}_arranged"] for k in (1, 2, 3, 4)], None, "paper"), reasoning="Okay, " + r.trace + "\n",
        generated_text="" if r.p1_truncated else str(r.p1_answer), truncated=r.p1_truncated, final_answer=r.p1_answer,
        is_correct=r.is_correct) for _, r in src.iterrows()]
    (root / "harness").mkdir()
    pd.DataFrame(rows).to_csv(root / "harness" / "phases.csv", index=False)
    (root / "harness" / "params.json").write_text(json.dumps(dict(
        rendered_example=sm.render(tok, rows[0]["prompt"], "native", False))))
    (root / "harness" / "analysis.json").write_text(json.dumps(dict(tau=6.78)))
    vr = root / "steer-Qwen3-0.6B-paradigm"
    vr.mkdir()
    H, g = model.config.hidden_size, torch.Generator().manual_seed(3)
    unit = lambda: (lambda x: x / x.norm())(torch.randn(H, generator=g))
    Ls = PARADIGM_TEST["step1_layers"]
    vecs = {k: {L: unit() for L in Ls} for k in ("V_transfer", "V_conf", "random_0", "random_1", "random_2")}
    torch.save(dict(vecs, scale_decision={L: 2.0 for L in Ls}, scale_trace={L: 1.0 for L in Ls}), vr / "vectors.pt")
    (vr / "eval_items.json").write_text(json.dumps(dict(question_index=evals)))
    src = src.set_index("question_index", drop=False)
    keep = {"commit": [sm.single_id(tok, "A"), sm.single_id(tok, "B")], "conf": sm.class_ids(tok)}
    out = {"commit": [], "conf": []}
    for q in evals:
        for kind, (_, text) in sm.paradigm_texts(tok, src.loc[q], "native").items():
            if kind in out:
                with torch.no_grad():
                    lp = model(input_ids=torch.tensor([tok(text).input_ids])).logits[0, -1].log_softmax(-1)[keep[kind]]
                out[kind].append(dict(question_index=q, **(sm.commit_readout if kind == "commit" else sm.conf_readout)(lp)))
    for kind, rs in out.items():
        pd.DataFrame(rs).to_csv(vr / f"paradigm_unsteered_{kind}.csv", index=False)
    return vr


def test_readouts(model):
    """paradigm --plan readouts on a fake source (Qwen3-0.6B with the Olmo tokenizer, so the answer call has the
    real token layout), Run A + B on 6 items, resume, refusal to write into the vectors run; (1) alpha 0 through the
    cached path = a plain full forward in each call and mode (direct and in the written rows); (2) end mode changes
    the steered layer's residual at t1 only (readout mode: dec only), cached = full; analyze_steering --readouts."""
    import analyze_steering
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Think")
    root, evals = Path(tempfile.mkdtemp()), [0, 1, 2, 3, 5, 7]
    vr = fake_readouts_inputs(model, tok, root, 8, evals)
    run = root / "steer-Qwen3-0.6B-readouts"
    run.mkdir()
    cfg = dict(PARADIGM_TEST, model=MODEL, source=str(root / "source"), plan="readouts", vectors_run_dir=str(vr),
               harness=str(root / "harness"), steps="A,B", kv_gb=0.05, max_rows=64, shard="")
    try:
        sm.run_paradigm(model, tok, vr, cfg)
        raise RuntimeError("wrote into the vectors run")
    except AssertionError as e:
        assert "refusing" in str(e), e
    t0 = time.time()
    sm.run_paradigm(model, tok, run, cfg)
    print(f"readouts plan, Run A + B on {len(evals)} items: {time.time() - t0:.0f}s")
    files = {f: f.stat().st_mtime for f in (run / "readouts").glob("*.csv")}
    assert len(files) == 2 * (3 + 3 + 3), sorted(f.name for f in files)  # chunk 2: 3 chunks per call, answer 5 items
    sm.run_paradigm(model, tok, run, cfg)
    assert {f: f.stat().st_mtime for f in (run / "readouts").glob("*.csv")} == files, "re-run rewrote finished files"
    assert sorted(f.name for f in vr.iterdir()) == ["eval_items.json", "paradigm_unsteered_commit.csv",
                                                     "paradigm_unsteered_conf.csv", "vectors.pt"]
    df = pd.concat(pd.read_csv(f) for f in files)
    assert set(df[df.call == "answer"].question_index) == set(evals) - {1}

    src = pd.read_csv(root / "source" / "paradigm.csv",
                      dtype={c: str for c in ["question", "trace"] + [f"choice_{k}_arranged" for k in (1, 2, 3, 4)]})
    src = src.set_index("question_index", drop=False)
    vecs = torch.load(vr / "vectors.pt")
    ans = sm.answer_items(tok, root / "harness", evals, "native")
    digits = sm.digit_token_ids(tok)[:4]
    spans = [sum(map(len, digits[:d])) for d in range(5)]
    keep = {"commit": [sm.single_id(tok, "A"), sm.single_id(tok, "B")], "answer": sum(digits, []),
            "verbal": sm.class_ids(tok)}
    cond = lambda mode, a=0, v=sm.NONE, L=24: dict(vector=v, layer=L, alpha=a, mode=mode, fifth=-1)

    # (1) alpha 0, cached path vs plain full forward, each call and mode
    worst = 0.0
    for q in evals:
        item = sm.paradigm_item(tok, src.loc[q], "native")
        for call, pos in (("commit", item["commit"]), ("verbal", item["conf"]), ("answer", ans.get(q, (None,))[0])):
            if pos is None:
                continue
            with torch.no_grad():
                ref = model(input_ids=pos["ids"][None]).logits[0, -1].float().log_softmax(-1)[keep[call]]
            for mode in ("end", "readout", "trace"):
                lp, std, ns = sm.steer_item(model, pos, [cond(mode)], vecs, keep[call], 0.05, 64, fp32=True)
                worst = max(worst, float((lp[0] - ref).abs().max()), float((std[0] - ref).abs().max()))
                assert ns == [0]
            chosen = ans[q][1] if call == "answer" else None
            ro = sm.call_readout(call, torch.stack([ref[a:b].max() for a, b in zip(spans, spans[1:])])
                                 if call == "answer" else ref, chosen, 6.78)
            col = {"commit": "logit_B", "verbal": "C", "answer": "M"}[call]
            z = df[(df.call == call) & (df.vector == "none") & (df.question_index == q)]
            assert set(z["mode"]) == ({"end", "readout", "trace"} if call == "verbal" else {"end", "trace"})
            for c in (col, col + "_std"):
                d = (z[c] - ro[col]).abs().max()
                worst = max(worst, d)
    print(f"(1) alpha 0 via the cached path (end / readout / trace, three calls, direct and written rows) vs full "
          f"forward: max |diff| {worst:.1e}")
    assert worst < 1e-4

    # (2) end mode adds at t1 only; readout mode at dec only (verbal call, where they differ)
    pos = sm.paradigm_item(tok, src.loc[evals[0]], "native")["conf"]
    ids, T = pos["ids"], len(pos["ids"])
    assert pos["t1"] < pos["dec"]
    for mode, want in (("end", [pos["t1"]]), ("readout", [pos["dec"]])):
        c = cond(mode, 8, "V_transfer")
        w, n = sm.paradigm_weights(c, pos, vecs, 0, T)
        seen = {}
        grab = lambda tag: (24, lambda m, a, o: seen.update({tag: sm.residual(o)[0].clone()}))
        with torch.no_grad():
            with sm.hooked(model, [grab("base")]):
                model(input_ids=ids[None])
            with sm.hooked(model, [(24, sm.weighted_hook(w[None], vecs["V_transfer"][24][None])), grab("st")]):
                ref = model(input_ids=ids[None]).logits[0, -1].float().log_softmax(-1)[keep["verbal"]]
        changed = ((seen["st"] - seen["base"]).abs().amax(-1) > 0).nonzero().flatten().tolist()
        assert changed == want and n == 1, (mode, changed, want)
        got = sm.steer_item(model, pos, [c], vecs, keep["verbal"], 0.05, 64, fp32=True)
        assert max((got[0][0] - ref).abs().max(), (got[1][0] - ref).abs().max()) < 1e-4
    print(f"(2) verbal call: end mode changes layer 24 at t1 = {pos['t1']} only, readout mode at dec = {pos['dec']} "
          f"only (of {T}); cached = full forward")

    main, sweep = analyze_steering.readouts_report(run, vr)
    text = "\n".join(sweep)
    for t in ("Check 1", "Check 2", "Table 1 (end)", "Table 1 (trace)", "Table 2", "Table 3", "Table 4", "P1 wrong",
              "All 6 eval items"):
        assert t in text, t
    (run / "readouts_report.md").write_text(text)
    print(f"analyze_steering --readouts: {len(main)} main lines, {len(sweep)} sweep lines -> {run / 'readouts_report.md'}")
    return run


def test_shipped_transfer():
    """The repo's V_transfer file is the Instruct run's vectors (real, shuffled), and unit-normalised it is the
    V_transfer of the RL 2300 paradigm run (checked where those runs are on disk); run folders carry the revision."""
    shipped = torch.load(sm.HERE / "data" / "vectors" / "olmo-3.1-32b-instruct-transfer.pt")
    res = Path(__file__).parent / "results"
    if (res / "steer-Olmo-3.1-32B-Instruct-main").exists():
        t = torch.load(res / "steer-Olmo-3.1-32B-Instruct-main" / "vectors.pt")
        assert all(torch.equal(shipped[k][L], t[k][L]) for k in ("real", "shuffled") for L in t["layers"])
        p = torch.load(res / "steer-Olmo-3.1-32B-Think-paradigm" / "vectors.pt")
        assert all(torch.allclose(p["V_transfer"][L], shipped["real"][L] / shipped["real"][L].norm()) for L in p["layers"])
    assert sm.transfer_path("") == sm.TRANSFER_FILE and sm.TRANSFER_FILE.endswith("olmo-3.1-32b-instruct-transfer.pt")
    assert sm.run_name("allenai/Olmo-3.1-32B-Think", "paradigm", "step_1900") == "steer-Olmo-3.1-32B-Think_step_1900-paradigm"
    assert sm.run_name("allenai/Olmo-3.1-32B-Think", "paradigm") == "steer-Olmo-3.1-32B-Think-paradigm"
    print(f"shipped V_transfer: layers {shipped['layers'][0]}-{shipped['layers'][-1]}, = the Instruct run's and the "
          f"paradigm run's; run folders include the revision")


if __name__ == "__main__":
    test_selection()
    test_shipped_transfer()
    test_answer_prefix()
    test_chat_template_from()
    test_olmo_think_detection()
    test_olmo3_arch()
    test_decision_cache_olmo3()
    test_paradigm_tokens_olmo()
    test_feed_weighted_olmo3()
    model, tok = sm.load_model(MODEL, "cpu")
    test_alpha0_identity(model, tok)
    test_trace_mode(model, tok)
    test_paradigm(model, tok)
    test_readouts_fp32_head()
    test_answer_call_olmo()
    test_readouts(model)
    if "e2e" in sys.argv:
        run = test_e2e(model, tok)
        test_stages_gate(model, tok, run)
        test_decision_e2e(model, tok)
        test_probe_recompute(model, tok)
        test_pretrace_e2e(model, tok)
