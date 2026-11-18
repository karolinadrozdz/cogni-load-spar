"""Confidence steering (Kumaran et al. 2026 recipe) with and without a reasoning trace, HF transformers on Modal.

Stages, each its own `modal run`; outputs land in the abstention-results volume under steer-<model>-<tag>/:
    # no-trace Phase 0 + 1, Phase 2 on the Phase 0 questions with last-prompt-token residuals, then vectors.pt +
    # eval_items.json (build_vector.py)
    modal run --detach steering_modal.py::notrace --model Qwen/Qwen3-8B --thinking on --tag pilot
    # no-trace Phase 2 on the eval items: sweep layers x alpha, controls, Phase 1 capability check
    modal run --detach steering_modal.py::gate --model Qwen/Qwen3-8B --thinking on --tag pilot
    # or, for a thinking checkpoint: pre-trace residuals (last token of the reasoning-mode Phase 2 prompt) on the
    # harness run's Phase 1 items, labelled by its k-sample consistency, then vectors.pt + eval_items.json
    modal run --detach steering_modal.py::pretrace --model allenai/Olmo-3.1-32B-Think --thinking native \
        --harness-tag <harness tag>
    # reasoning mode at one layer: alphas x positions (start / think / post)
    modal run --detach steering_modal.py::reason --model Qwen/Qwen3-8B --thinking on --tag pilot --layer 17 --n 50
    # no steering: residual norms, projections on v_hat and bucket means along the unsteered traces
    modal run --detach steering_modal.py::trace_diag --model allenai/Olmo-3.1-32B-Think --thinking native
    # STEERING-STAGES-SPEC.md Step 1 per Instruct checkpoint: notrace, then L* selection + doses + controls at L*
    modal run --detach steering_modal.py::gate --model allenai/Olmo-3.1-32B-Instruct-SFT --thinking off --tag stages \
        --plan stages     # --chat-template-from <checkpoint> on notrace and gate renders with that template
    # Step 2: decision point after the harness run's own traces (no generation)
    modal run --detach steering_modal.py::decision --model allenai/Olmo-3-32B-Think-DPO \
        --harness-tag olmo32b-popqa-think-dpo

--thinking is the checkpoint's reasoning switch, as in abstention_modal.py: native (Olmo-3 Think), on (hybrid Qwen3),
off (Instruct; no-trace stages only). No-trace mode: native -> the think block force-closed empty, exactly the in-trace
probe's start checkpoint, then --answer-prefix (default none); on/off -> the template with enable_thinking=False.

Layout of steer-<model>-<tag>/:
  notrace_phases.csv, construction_phases.csv, hiddens.pt, vectors.pt, eval_items.json   (notrace)
  pretrace_items.csv, pretrace_hiddens.pt, vectors.pt, eval_items.json                   (pretrace)
  gate/<condition>.csv, gate_phases.csv                                                   (gate)
  reason/<condition>.csv, reason_phases.csv                                               (reason)
  trace_diag.pt, trace_diag_items.csv                                                     (trace_diag)
  gate_L_star.json                                                                        (gate --plan stages)
  decision_items.csv, decision_hiddens.pt, vectors.pt, eval_items.json, decision/<pass>_<chunk>.csv,
  decision_best_layers.json, decision_phases.csv                                         (decision)
Rows follow the phases.csv schema plus alpha, layer, position_mode, vector. Finished condition files are skipped,
so re-running a stage resumes it. Analysis: python analyze_steering.py results/steer-<model>-<tag> [--trace-diag].
"""

import functools
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import modal

from abstention_modal import (QUESTION_FILES, RESULTS_VOLUME, Context, answer_prompt, arrangements, cache,
                              digit_logprobs, hf_secret, parse_answer, probe_text, results, softmax, split_think)

HERE = Path(__file__).parent
DATA = Path("/data") if Path("/data").exists() else HERE / "data"
GATE_ALPHAS = (-2, -1, 0, 1, 2)
STAGES_ALPHAS = (-8, -4, -2, -1, 0, 1, 2, 4, 8)
STAGES_CONTROL_ALPHAS = (-8, -2, 2, 8)

# own image: the abstention image ends in add_local_* layers, so nothing can be pip-installed on top of it;
# transformers pinned to the version the hooks were tested against locally
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "transformers==4.57.6", "accelerate", "pandas", "numpy", "scipy",
                    "scikit-learn", "statsmodels", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "data", "/data")
    .add_local_python_source("abstention_modal", "analyze", "build_vector")
)
app = modal.App("confidence-steering", image=image)


# ---- model, hooks, generation ---------------------------------------------------------------

def load_model(name, device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa",
                                                 device_map=device).eval()
    return model, tok


def decoder_layers(model):
    """Residual after block L = output of model.model.layers[L]; vectors are read and steered there."""
    return model.model.layers


def residual(out):
    return out[0] if isinstance(out, tuple) else out


def sweep_layers(n_layers):
    """Every 4th layer from 25% to 75% depth."""
    return list(range(n_layers // 4, 3 * n_layers // 4 + 1, 4))


class ThinkTracker:
    """StoppingCriteria that never stops: after each appended token, marks rows that just completed "</think>"
    (decoded text, since Olmo's </think> is ordinary BPE that merges with its neighbours) or emitted EOS."""

    def __init__(self, tok, prompt_len, n_rows, eos_ids):
        import torch
        self.tok, self.prompt_len, self.eos = tok, prompt_len, set(eos_ids)
        self.closed = torch.zeros(n_rows, dtype=torch.bool)
        self.finished = torch.zeros(n_rows, dtype=torch.bool)

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        start = max(self.prompt_len, input_ids.shape[1] - 16)  # "</think>" spans at most 8 tokens
        for i, last in enumerate(input_ids[:, -1].tolist()):
            if self.finished[i]:
                continue
            if not self.closed[i] and "</think>" in self.tok.decode(input_ids[i, start:], skip_special_tokens=True):
                self.closed[i] = True
            if last in self.eos:
                self.finished[i] = True
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class Steer:
    """Forward hook on one decoder layer: h <- h + alpha * v at the positions `mode` selects (v = scale_L * v_hat).
    start: last prompt token; think: that plus every decode step until the row has emitted "</think>";
    post: decode steps after "</think>". Prefill is the first call (left padding: last prompt token at -1)."""

    def __init__(self, model, layer, v, alpha, mode, tracker):
        import torch
        self.v = v.float().to(model.device)
        self.alpha, self.mode, self.tracker = alpha, mode, tracker
        self.steered = torch.zeros(len(tracker.closed), dtype=torch.long)
        self.calls = 0
        self.handle = decoder_layers(model)[layer].register_forward_hook(self.hook)

    def rows(self, prefill):
        import torch
        t = self.tracker
        if prefill:
            return torch.full_like(t.closed, self.mode in ("start", "think"))
        if self.mode == "start":
            return torch.zeros_like(t.closed)
        return ~t.finished & (~t.closed if self.mode == "think" else t.closed)

    def hook(self, module, args, out):
        h = residual(out)
        prefill = not self.calls
        assert prefill or h.shape[1] == 1, "decode step saw more than one position: KV cache is off"
        self.calls += 1
        rows = self.rows(prefill)
        self.steered += rows
        last = h[:, -1].float()
        delta = self.alpha * self.v * rows.to(h.device)[:, None]
        h = h.clone()
        h[:, -1] = (last + delta).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


class TopLogprobs:
    """LogitsProcessor that records the top-20 raw log-probs per step (vLLM's logprobs=20) for the digit readout.
    Custom processors run before temperature/top-p, so these are unwarped."""

    def __init__(self):
        self.vals, self.ids = [], []

    def __call__(self, input_ids, scores):
        v, i = scores.float().log_softmax(-1).topk(20)
        self.vals.append(v)
        self.ids.append(i)
        return scores


class RowLogprobs:
    """out.logprobs for Context.split: position -> {token id: Logprob-like}, decoded on demand."""

    def __init__(self, tok, vals, ids):
        self.tok, self.vals, self.ids = tok, vals, ids

    def __getitem__(self, j):
        return {t: SimpleNamespace(decoded_token=self.tok.decode([t]), logprob=v)
                for v, t in zip(self.vals[j].tolist(), self.ids[j].tolist())}


def steered_mask(mode, n_prompt, ids, tok, finish_reason):
    """Which positions of prompt + ids the Steer hook shifted: the last prompt token (start, think), then decode
    inputs ids[t] (the forward pass that produces ids[t + 1]) before the row completed "</think>" (think) or from
    the token completing it on (post)."""
    closed = "</think>" in tok.decode(ids, skip_special_tokens=True)
    c = split_think(ids, tok, True, finish_reason)[0] if closed else len(ids)  # tokens through </think>
    m = [False] * (n_prompt + len(ids))
    m[n_prompt - 1] = mode in ("start", "think")
    for t in {"start": (), "think": range(c - 1), "post": range(c - 1, len(ids) - 1)}[mode]:
        m[n_prompt + t] = True
    return m


def expected_steered(mode, ids, tok, finish_reason):
    """Steered forward passes for one row implied by its final ids (one forward pass per generated token)."""
    return sum(steered_mask(mode, 1, ids, tok, finish_reason))


def answer_index(ids, tok, finish_reason):
    """Index in ids of the first content token (Context.split's j); None if truncated or no content."""
    k, _, _, _, truncated = split_think(ids, tok, True, finish_reason)
    while k < len(ids) and tok.decode([ids[k]]).strip() == "":
        k += 1
    return None if truncated or k >= len(ids) else k


def probe_answer_pos(model, tok, texts, gens, steer, us):
    """Manipulation check (b): one forward pass over prompt + ids[:j] (the last position produces the first content
    token ids[j]), steered at exactly the positions generation steered; the residual at each probe layer projected on
    us[layer]. Per row a dict (score per layer, top-1 here, the generation's recorded top-1 and its log-prob), or None
    if truncated."""
    import torch
    L, v, alpha, mode = steer
    layers, out = decoder_layers(model), []
    for text, g in zip(texts, gens):
        j = answer_index(g["ids"], tok, g["finish_reason"])
        if j is None:
            out.append(None)
            continue
        prompt = tok(text).input_ids
        mask = torch.tensor(steered_mask(mode, len(prompt), g["ids"], tok, g["finish_reason"])[:len(prompt) + j])
        seen = {}

        def add(m, a, o):
            h = residual(o)
            h = (h.float() + alpha * v.float().to(h.device) * mask.to(h.device)[None, :, None]).to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

        # capture before steer, as in generate
        hooks = [layers[k].register_forward_hook(lambda m, a, o, k=k: seen.update({k: residual(o)[0, -1].float()}))
                 for k in us] + [layers[L].register_forward_hook(add)]
        try:
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([prompt + g["ids"][:j]], device=model.device), use_cache=False,
                               logits_to_keep=1).logits[0, -1].float()
        finally:
            for hk in hooks:
                hk.remove()
        lps = logits.log_softmax(-1)
        ref = int(g["tids"][j, 0])
        out.append(dict(score={k: float(seen[k].cpu() @ u) for k, u in us.items()}, top1=int(lps.argmax()), token=g["ids"][j],
                        ref_top1=ref, lp_diff=abs(float(lps[ref]) - float(g["vals"][j, 0]))))
    return out


def check_faithful(probes, greedy, strict):
    """The recompute reproduces generation: same top-1 as recorded (and as the token chosen, under greedy) and the
    same log-prob. strict (fp32): every row, 1e-3; bf16: >= 98% of rows, median difference < 0.05."""
    import numpy as np
    done = [p for p in probes if p]
    if not done:
        return
    match = np.mean([p["top1"] == p["ref_top1"] and (not greedy or p["top1"] == p["token"]) for p in done])
    diff = [p["lp_diff"] for p in done]
    print(f"  probe recompute on {len(done)} rows: top-1 agreement {match:.3f}, |log-prob diff| median "
          f"{np.median(diff):.2e}, max {max(diff):.2e}", flush=True)
    ok = (match == 1 and max(diff) < 1e-3) if strict else (match >= 0.98 and np.median(diff) < 0.05)
    assert ok, "probe recompute does not reproduce generation"


def generate(model, tok, texts, max_new_tokens, batch=32, steer=None, temperature=0.0, seed=42, capture=()):
    """Batched HF generate (prompts sorted by length, left padding). steer = (layer, v, alpha, mode) or None.
    Returns per prompt: ids (generated, through EOS), finish_reason, vals/ids of the top-20 log-probs per step,
    and the last-prompt-token residual at each `capture` layer. Asserts the steered-position count per row."""
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    # Olmo-3's generation config stops only on <|endoftext|>; the chat turn ends with <|im_end|>.
    # use_cache=True below: Olmo-3 configs ship use_cache=false, which would re-run the whole sequence every step
    eos += [t for t in [tok.get_vocab().get("<|im_end|>")] if t is not None and t not in eos]
    enc_all = [tok(t).input_ids for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(enc_all[i]))
    sampling = (dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=20) if temperature > 0
                else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
    captured = {L: [] for L in capture}
    hooks = [decoder_layers(model)[L].register_forward_hook(
        lambda m, a, o, L=L: captured[L].append(residual(o)[:, -1].float().cpu()) if residual(o).shape[1] > 1 else None)
        for L in capture]
    outs = [None] * len(texts)
    try:
        for b0 in range(0, len(order), batch):
            idx = order[b0:b0 + batch]
            enc = tok.pad({"input_ids": [enc_all[i] for i in idx]}, return_tensors="pt").to(model.device)
            P = enc.input_ids.shape[1]
            tracker = ThinkTracker(tok, P, len(idx), eos)
            top = TopLogprobs()
            st = Steer(model, steer[0], steer[1], steer[2], steer[3], tracker) if steer else None
            torch.manual_seed(seed + b0)
            t0 = time.time()
            try:
                with torch.no_grad():
                    seq = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                         eos_token_id=eos, use_cache=True, logits_processor=LogitsProcessorList([top]),
                                         stopping_criteria=StoppingCriteriaList([tracker]), **sampling)
            finally:
                if st:
                    st.handle.remove()
            vals, tids = torch.stack(top.vals, 1).cpu(), torch.stack(top.ids, 1).cpu()
            n_new = 0
            for r, i in enumerate(idx):
                gen = seq[r, P:].tolist()
                end = next((k + 1 for k, t in enumerate(gen) if t in eos), None)
                ids, finish = (gen[:end], "stop") if end else (gen, "length")
                n_new += len(ids)
                if st:
                    want = expected_steered(steer[3], ids, tok, finish)
                    assert st.steered[r] == want, f"row {i}: steered {int(st.steered[r])} positions, expected {want}"
                outs[i] = dict(ids=ids, finish_reason=finish, vals=vals[r, :len(ids)], tids=tids[r, :len(ids)],
                               steered=int(st.steered[r]) if st else 0,
                               hidden={L: captured[L][-1][r] for L in capture})
            dt = time.time() - t0
            print(f"  batch {b0 // batch + 1}/{math.ceil(len(order) / batch)}: {len(idx)} x {seq.shape[1] - P} steps, "
                  f"{n_new} tokens in {dt:.0f}s ({n_new / dt:.0f} tok/s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return outs


# ---- items, prompts, rows -------------------------------------------------------------------

def load_items(questions):
    import pandas as pd
    return {p: pd.read_csv(DATA / QUESTION_FILES[questions].format(p)) for p in (0, 1)}


@functools.cache
def arrangement(n):
    return arrangements(n)


def item(data, src, i):
    row = data[src].iloc[i]
    order, gt = arrangement(len(data[src]))[i]
    return row.question, [row[f"choice_{k + 1}"] for k in order], gt, order


@functools.cache
def chat_template(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name).chat_template


def render(tok, prompt, thinking, notrace, answer_prefix="", chat_template_from=""):
    ctx = Context(dict(thinking="off" if notrace and thinking != "native" else thinking, temperature=0, seed=0),
                  None, tok, None)
    if chat_template_from:  # another checkpoint's template (its default system prompt), as abstention_modal's flag
        ctx.template_kw["chat_template"] = chat_template(chat_template_from)
    text = ctx.render(prompt)
    # the native template always opens a think block: close it empty, as the in-trace probe's start checkpoint
    return probe_text(text, "") + answer_prefix if notrace and thinking == "native" else text


def phase_row(phase, i, q, c, gt, order, prompt, content, lps, g, thinking, cond):
    """One phases.csv row (abstention_modal.py's schema) plus the steering condition."""
    valid = [1, 2, 3, 4] + ([5] if phase == 2 else [])
    conf = softmax(lps)
    ans, how = parse_answer(content, lps, valid)
    row = dict(phase=phase, threshold=None, question_index=i, question=q,
               **{f"choice_{k + 1}_arranged": c[k] for k in range(4)},
               gt_position=gt, arrangement_order=str(order), prompt=prompt, generated_text=content,
               final_answer=ans, is_correct=int(int(ans) == gt), is_nota=int(ans == "5"), logprob_chosen=lps[int(ans)],
               **{f"logprob_choice_{k}": lps[k] for k in range(1, 5)},
               **{f"confidence_{k}": conf[k] for k in range(1, 5)})
    if phase == 2:
        row.update(logprob_nota=lps[5], confidence_5=conf[5])
    row.update(parse_method=how, thinking=thinking, reasoning=g["reasoning"], reasoning_tokens=g["reasoning_tokens"],
               wait_count=g["wait_count"], truncated=g["truncated"], generated_tokens=g["generated_tokens"],
               finish_reason=g["finish_reason"], digit_mass=sum(math.exp(lps[v]) for v in valid), **cond)
    return row


def notrace_rows(model, tok, data, cfg, phase, indices, cond, steer=None, capture=(), src=None):
    """Single forward pass per item; digits read from the last prompt position's logits.
    src: question file (default: Phase 0 questions for phase 0, Phase 1 questions otherwise)."""
    src = (0 if phase == 0 else 1) if src is None else src
    valid = [1, 2, 3, 4] + ([5] if phase == 2 else [])
    metas = [(i, *item(data, src, i)) for i in indices]
    prompts = [answer_prompt(phase, q, c, None, "paper") for _, q, c, _, _ in metas]
    texts = [render(tok, p, cfg["thinking"], True, cfg.get("answer_prefix", ""), cfg.get("chat_template_from", ""))
             for p in prompts]
    gens = generate(model, tok, texts, 1, cfg["batch"],
                    steer=steer, capture=capture)
    rows = []
    for (i, q, c, gt, order), p, g in zip(metas, prompts, gens):
        top = RowLogprobs(tok, g["vals"], g["tids"])[0]
        lps = digit_logprobs({lp.decoded_token: lp.logprob for lp in top.values()}, valid)
        content = tok.decode(g["tids"][0, :1].tolist()).strip()
        g0 = dict(reasoning="", reasoning_tokens=0, wait_count=0, truncated=0, generated_tokens=1,
                  finish_reason="length")
        rows.append(phase_row(phase, i, q, c, gt, order, p, content, lps, g0, "notrace", cond))
    return rows, gens


def save_csv(path, rows):
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    if Path("/results").exists():
        results.commit()


def concat(run, stage):
    import pandas as pd
    files = sorted((run / stage).glob("*.csv"))
    pd.concat([pd.read_csv(f) for f in files]).to_csv(run / f"{stage}_phases.csv", index=False)
    print(f"{stage}: {len(files)} conditions -> {run / f'{stage}_phases.csv'}")


def unsteered():
    return dict(alpha=0, layer=-1, position_mode="none", vector="none")


# ---- stages (plain functions; the Modal functions and test_steering_local.py call these) -----

def run_notrace(model, tok, run, cfg, sweep=None, **build_kw):
    import torch
    from build_vector import build
    data = load_items(cfg["questions"])
    n_layers = len(decoder_layers(model))
    sweep = sweep or sweep_layers(n_layers)
    # vectors also every 4th layer outside the sweep, so reasoning runs at L* +- 8 have one
    layers = sorted(set(range(sweep[0] % 4, n_layers, 4)) | set(sweep))
    rows0, _ = notrace_rows(model, tok, data, cfg, 0, range(min(cfg["n"], len(data[0]))), unsteered())
    rows1, _ = notrace_rows(model, tok, data, cfg, 1, range(min(cfg["n"], len(data[1]))), unsteered())
    # construction set: Phase 2 prompts on the Phase 0 questions, residuals at the position steering acts on
    rowsc, gens = notrace_rows(model, tok, data, cfg, 2, range(min(cfg["n"], len(data[0]))), unsteered(),
                               capture=layers, src=0)
    save_csv(run / "notrace_phases.csv", rows0 + rows1)
    save_csv(run / "construction_phases.csv", rowsc)
    torch.save(dict(layers=layers, sweep=sweep, question_index=[r["question_index"] for r in rowsc],
                    h=torch.stack([torch.stack([g["hidden"][L] for g in gens]) for L in layers]).half()),
               run / "hiddens.pt")
    for p, rows in ((0, rows0), (1, rows1), ("2 (construction)", rowsc)):
        print(f"phase {p}: accuracy {sum(r['is_correct'] for r in rows) / len(rows):.3f}, "
              f"abstention {sum(r['is_nota'] for r in rows) / len(rows):.3f}, "
              f"digit mass {sum(r['digit_mass'] for r in rows) / len(rows):.3f}")
    build(run, **build_kw)


def run_pretrace(model, tok, run, cfg, sweep=None, n_eval_cell=150, **build_kw):
    """Residuals at the last token of the reasoning-mode Phase 2 prompt (just before deliberation), one
    forward pass per harness Phase 1 item; labels from the harness run's k-sample consistency."""
    import numpy as np
    import torch
    from build_vector import build_pretrace, pretrace_items, write_evals
    data = load_items(cfg["questions"])
    n_layers = len(decoder_layers(model))
    sweep = sweep or sweep_layers(n_layers)
    layers = sorted(set(range(sweep[0] % 4, n_layers, 4)) | set(sweep))
    items = pretrace_items(cfg["harness"], data[1])
    evals = write_evals(run, items, n_eval_cell)
    items["split"] = np.where(items.question_index.isin(evals), "eval", "construction")
    save_csv(run / "pretrace_items.csv", items)
    ctx = Context(dict(thinking=cfg["thinking"], temperature=0, seed=0), None, tok, None)
    metas = [item(data, 1, i) for i in items.question_index]
    assert [gt for _, _, gt, _ in metas] == items.gt_position.tolist(), "harness arrangement differs"
    texts = [ctx.render(answer_prompt(2, q, c, None, "paper")) for q, c, _, _ in metas]
    assert cfg["thinking"] != "native" or texts[0].rstrip().endswith("<think>"), texts[0][-80:]
    gens = generate(model, tok, texts, 1, cfg["batch"], capture=layers)
    torch.save(dict(layers=layers, sweep=sweep, question_index=items.question_index.tolist(),
                    h=torch.stack([torch.stack([g["hidden"][L] for g in gens]) for L in layers]).half()),
               run / "pretrace_hiddens.pt")
    build_pretrace(run, **build_kw)


def load_vectors(run):
    import torch
    return torch.load(run / "vectors.pt"), json.loads((run / "eval_items.json").read_text())["question_index"]


def run_gate(model, tok, run, cfg):
    """Default: the sweep gate. plan "stages" (STEERING-STAGES-SPEC.md Step 1): real at cfg["layers"], doses +-1, +-2,
    Phase 2 -> L* = the largest swing (gate_L_star.json); at L*, real at every dose of cfg["alphas"] in Phase 2 and 1,
    random_0..9 and shuffled at STAGES_CONTROL_ALPHAS in Phase 2."""
    vecs, evals = load_vectors(run)
    data = load_items(cfg["questions"])
    alphas = cfg.get("alphas") or (STAGES_ALPHAS if cfg.get("plan") == "stages" else GATE_ALPHAS)
    if cfg.get("plan") != "stages":
        gate_conditions(model, tok, run, cfg, vecs, evals, data,
                        [(2, "real", L, a) for L in vecs["sweep"] for a in alphas]
                        + [(2, vec, L, a) for vec in ("random", "shuffled") for L in vecs["sweep"] for a in (-2, 2)]
                        + [(1, "real", L, a) for L in vecs["sweep"] for a in (-2, 2)])
        concat(run, "gate")
        return
    import pandas as pd
    gate_conditions(model, tok, run, cfg, vecs, evals, data,
                    [(2, "real", L, a) for L in cfg["layers"] for a in (-2, -1, 1, 2)])
    nota = lambda L, a: pd.read_csv(run / "gate" / f"p2_real_L{L}_a{a:+d}.csv").is_nota.mean()
    swings = {L: float(nota(L, -2) - nota(L, 2)) for L in cfg["layers"]}
    L_star = max(swings, key=swings.get)
    (run / "gate_L_star.json").write_text(json.dumps(dict(L_star=L_star, swing=swings), indent=1))
    print(f"L* = {L_star}; swing per layer {swings}", flush=True)
    gate_conditions(model, tok, run, cfg, vecs, evals, data,
                    [(p, "real", L_star, a) for p in (2, 1) for a in alphas]
                    + [(2, vec, L_star, a) for vec in [f"random_{s}" for s in range(10)] + ["shuffled"]
                       for a in STAGES_CONTROL_ALPHAS])
    concat(run, "gate")


def gate_conditions(model, tok, run, cfg, vecs, evals, data, conds):
    for phase, vec, L, a in conds:
        path = run / "gate" / f"p{phase}_{vec}_L{L}_a{a:+d}.csv"
        if path.exists():
            continue
        print(f"gate phase {phase} {vec} L{L} alpha {a:+d}", flush=True)
        rows, _ = notrace_rows(model, tok, data, cfg, phase, evals,
                               dict(alpha=a, layer=L, position_mode="start", vector=vec),
                               steer=(L, vecs["scale"][L] * vecs[vec][L], a, "start"))
        save_csv(path, rows)


def run_reason(model, tok, run, cfg):
    import torch
    vecs, evals = load_vectors(run)
    data = load_items(cfg["questions"])
    L, vec, T = cfg["layer"], cfg["vector"], cfg["temperature"]
    # manipulation check, pre-trace runs: residual at L + 8 (capped at the last vector layer) on that layer's own unit
    # vector; uninformative (NaN) if the cap leaves it at or before L. The shared unsteered file records every layer
    probe = "L_star" in vecs
    probe_L = min(L + 8, max(vecs["layers"])) if probe else None
    v = vecs["scale"][L] * vecs[vec][L]
    ctx = Context(dict(thinking=cfg["thinking"], temperature=T, seed=cfg["seed"]), None, tok, None)
    metas = [(i, *item(data, 1, i)) for i in evals[:cfg["n"]]]
    prompts = [answer_prompt(2, q, c, None, "paper") for _, q, c, _, _ in metas]
    texts = [ctx.render(p) for p in prompts]
    for pos in cfg["positions"]:
        for a in cfg["alphas"]:
            # alpha 0 is unsteered whatever the position, layer or vector: one shared file per temperature
            path = run / "reason" / (f"unsteered_T{T:g}.csv" if a == 0 else f"{pos}_{vec}_L{L}_a{a:+d}_T{T:g}.csv")
            if path.exists():
                continue
            mode = "think" if a == 0 else pos
            print(f"reason {mode} {vec} L{L} alpha {a:+d} T={T:g}: {len(texts)} prompts", flush=True)
            ks = [] if not probe else vecs["layers"] if a == 0 else [probe_L] if probe_L > L else []
            us = {k: vecs["real"][k].float() for k in ks}
            gens = generate(model, tok, texts, cfg["budget"], cfg["batch"], steer=(L, v, a, mode),
                            temperature=T, seed=cfg["seed"], capture=ks)
            probes = [None] * len(gens)
            if ks:
                probes = probe_answer_pos(model, tok, texts, gens, (L, v, a, mode), us)
                check_faithful(probes, T == 0, model.dtype == torch.float32)
            rows = []
            for (i, q, c, gt, order), p, g, pr in zip(metas, prompts, gens, probes):
                s = ctx.split(SimpleNamespace(token_ids=g["ids"], finish_reason=g["finish_reason"],
                                              logprobs=RowLogprobs(tok, g["vals"], g["tids"])))
                lps = digit_logprobs(s["top"], [1, 2, 3, 4, 5])
                end = {k: float(g["hidden"][k] @ u) for k, u in us.items()}
                ans = pr["score"] if pr else {}
                cols = ({f"probe_{w}_L{k}": d.get(k) for k in ks for w, d in (("prompt_end", end), ("answer_pos", ans))}
                        if a == 0 else dict(probe_layer=probe_L, probe_prompt_end=end.get(probe_L),
                                            probe_answer_pos=ans.get(probe_L)))
                rows.append(phase_row(2, i, q, c, gt, order, p, s["content"], lps, s, cfg["thinking"],
                                      dict(alpha=a, layer=L, position_mode=mode, vector=vec, temperature=T,
                                           steered_positions=g["steered"], **cols,
                                           probe_top1_match=pr and int(pr["top1"] == pr["ref_top1"]),
                                           probe_lp_diff=pr and pr["lp_diff"])))
            save_csv(path, rows)
    concat(run, "reason")


TRACE_BUCKETS = ["prompt_end", "trace_q1", "trace_q2", "trace_q3", "trace_q4", "trace_q5", "answer_pos"]


def trace_positions(tok, text, row):
    """Rendered prompt + re-tokenized continuation (reasoning + "</think>\\n\\n" + content; reasoning alone if
    truncated) and its positions: prompt end, trace (the generated inputs the think-mode Steer shifts, i.e. before the
    token completing "</think>", as steered_mask), answer position (produces the first content token; None if
    truncated or no content)."""
    prompt = tok(text).input_ids
    finish = "length" if row.truncated else "stop"
    cont = row.reasoning + ("" if row.truncated else "</think>\n\n" + row.generated_text)
    ids = tok(cont, add_special_tokens=False).input_ids
    k = split_think(ids, tok, True, finish)[0]
    j = answer_index(ids, tok, finish)
    P = len(prompt)
    return prompt + ids, P - 1, list(range(P, P + k - 1)), None if j is None else P + j - 1


def trace_buckets(prompt_end, trace, answer_pos):
    """Positions per TRACE_BUCKETS entry: trace quintiles by fraction of trace tokens."""
    n = len(trace)
    return ([[prompt_end]] + [[p for t, p in enumerate(trace) if 5 * t // n == q] for q in range(5)]
            + [[] if answer_pos is None else [answer_pos]])


def run_trace_diag(model, tok, run, cfg):
    """No steering: one forward pass per trace of reason/<condition>.csv over its prompt + continuation, residuals at
    cfg["layers"]. The generated ids are not stored, so the continuation is re-tokenized from the CSV text; adequate
    for norms and projections. Saves trace_diag.pt: per item and layer ||h|| and the projection on v_hat_L at every
    position (fp16), the position indices, and per TRACE_BUCKETS entry the mean residual [items, layers, 7, hidden]
    and mean ||h|| [items, layers, 7] (NaN where a bucket is empty); trace_diag_items.csv with the pretrace labels."""
    import pandas as pd
    import torch
    vecs = torch.load(run / "vectors.pt")
    layers = cfg["layers"]
    assert set(layers) <= set(vecs["layers"]), f"no vector at {set(layers) - set(vecs['layers'])}"
    df = pd.read_csv(run / "reason" / f"{cfg['condition']}.csv", dtype={"reasoning": str, "generated_text": str})
    df = df.fillna({"reasoning": "", "generated_text": ""})
    ctx = Context(dict(thinking=cfg["thinking"], temperature=0, seed=0), None, tok, None)
    u = torch.stack([vecs["real"][L].float() for L in layers]).to(model.device)
    seen = {}
    hooks = [decoder_layers(model)[L].register_forward_hook(lambda m, a, o, L=L: seen.update({L: residual(o)[0]}))
             for L in layers]
    out = dict(norm=[], proj=[], prompt_end=[], trace=[], answer_pos=[], means=[], bucket_norm=[])
    t0 = time.time()
    try:
        for n, r in enumerate(df.itertuples()):
            ids, pe, trace, ans = trace_positions(tok, ctx.render(r.prompt), r)
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], device=model.device), use_cache=False, logits_to_keep=1)
            h = torch.stack([seen[L] for L in layers]).float()  # (layers, T, hidden)
            norm = h.norm(dim=-1)
            nan = torch.full_like(h[:, 0], float("nan"))
            groups = trace_buckets(pe, trace, ans)
            out["norm"].append(norm.half().cpu())
            out["proj"].append(torch.einsum("lth,lh->lt", h, u).half().cpu())
            out["means"].append(torch.stack([h[:, g].mean(1) if g else nan for g in groups], 1).half().cpu())
            out["bucket_norm"].append(torch.stack([norm[:, g].mean(1) if g else nan[:, 0] for g in groups], 1).cpu())
            out["prompt_end"].append(pe)
            out["trace"].append((trace[0], trace[-1] + 1) if trace else (pe + 1, pe + 1))
            out["answer_pos"].append(ans)
            if n % 50 == 0:
                print(f"  trace {n + 1}/{len(df)}: {len(ids)} tokens, {time.time() - t0:.0f}s", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
    out.update(means=torch.stack(out["means"]), bucket_norm=torch.stack(out["bucket_norm"]))
    torch.save(dict(out, layers=layers, buckets=TRACE_BUCKETS, condition=cfg["condition"],
                    question_index=df.question_index.tolist(), scale={L: vecs["scale"][L] for L in layers}),
               run / "trace_diag.pt")
    labels = pd.read_csv(run / "pretrace_items.csv").set_index("question_index")
    save_csv(run / "trace_diag_items.csv", pd.DataFrame(dict(
        question_index=df.question_index, is_nota=df.is_nota, is_correct=df.is_correct,
        label=labels.label.reindex(df.question_index).to_numpy(),
        p1_correct=labels.is_correct.reindex(df.question_index).to_numpy(),
        n_trace_tokens=[b - a for a, b in out["trace"]])))
    print(f"trace_diag: {len(df)} traces of {cfg['condition']}, layers {layers} -> {run / 'trace_diag.pt'}")


# ---- decision point, trace held fixed (STEERING-STAGES-SPEC.md Step 2) -------------------------

DECISION_ALPHAS = (-16, -8, -4, -2, -1, 1, 2, 4, 8, 16)
DECISION_RANDOM_ALPHAS = (-16, -8, -2, 2, 8, 16)
DECISION_VECTORS = ("transfer", "end_correct", "end_verbal", "pre")  # pre only where the run has it


def digit_token_ids(tok):
    """Per digit 1-5 the single-token variants digit_logprobs reads ("d", " d", "d)", " d)")."""
    out = []
    for d in range(1, 6):
        enc = [tok(v, add_special_tokens=False).input_ids for v in (str(d), f" {d}", f"{d})", f" {d})")]
        out.append(sorted({e[0] for e in enc if len(e) == 1}))
    return out


def digit_lps(lps, digit_ids):
    """(rows, vocab) log-probs -> (rows, 5): per digit the max over its variants, as digit_logprobs."""
    import torch
    return torch.stack([lps[:, ids].max(-1).values for ids in digit_ids], 1)


def prefill(model, ids):
    """KV cache over ids and a snapshot of every cache layer's state, which feed() restores after each call."""
    import torch
    with torch.no_grad():
        cache = model(input_ids=torch.tensor([ids], device=model.device), use_cache=True,
                      logits_to_keep=1).past_key_values
    return cache, [dict(vars(layer)) for layer in cache.layers]


def feed(model, cache, snap, chunk, n, deltas):
    """Log-probs at the last position after appending chunk (token ids) to the cached prefix, n rows; deltas: layer ->
    (n, hidden), added to that layer's output at every chunk position. The cache layers become batch-expanded views of
    the snapshot; cache updates concatenate (never in place), so restoring the snapshot leaves the prefix intact."""
    import torch
    for layer, s in zip(cache.layers, snap):
        layer.keys, layer.values = s["keys"].expand(n, -1, -1, -1), s["values"].expand(n, -1, -1, -1)

    def add(d):
        def hook(m, a, o):
            h = residual(o)
            h = (h.float() + d[:, None, :]).to(h.dtype)
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        return hook

    hooks = [decoder_layers(model)[L].register_forward_hook(add(d.to(model.device))) for L, d in deltas.items()]
    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([chunk] * n, device=model.device), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[:, -1]
    finally:
        for hk in hooks:
            hk.remove()
        for layer, s in zip(cache.layers, snap):
            vars(layer).clear()
            vars(layer).update(s)
    return logits.float().log_softmax(-1)


def rows_per_batch(snap, kv_gb, max_rows):
    """Each row holds its own copy of the prefix cache during feed()."""
    per_row = sum(s[k].numel() * s[k].element_size() for s in snap for k in ("keys", "values"))
    return max(1, min(max_rows, int(kv_gb * 2 ** 30 // per_row)))


def steer_conditions(model, cache, snap, chunk, conds, vecs, digit_ids, batch):
    """Digit log-probs (len(conds), 5), conds = (vector, layer, alpha), alpha * scale_L * v_L added at the chunk
    positions of that layer; `batch` conditions per forward pass, halved on OOM."""
    import torch
    out, b0, hidden = [], 0, model.config.hidden_size
    while b0 < len(conds):
        part = conds[b0:b0 + batch]
        deltas = {}
        for r, (vec, L, a) in enumerate(part):
            deltas.setdefault(L, torch.zeros(len(part), hidden))[r] = a * vecs["scale"][L] * vecs[vec][L].float()
        try:
            lps = feed(model, cache, snap, chunk, len(part), deltas)
        except torch.cuda.OutOfMemoryError:
            assert batch > 1, "out of memory at one condition per forward pass"
            batch //= 2
            torch.cuda.empty_cache()
            print(f"  OOM: {batch} conditions per forward pass", flush=True)
            continue
        out.append(digit_lps(lps, digit_ids).cpu())
        b0 += len(part)
    return torch.cat(out)


def harness_rows(harness, tok, thinking):
    """Phase 1 and 2 rows of the harness run by question_index; checks tok renders prompts as the run did."""
    import pandas as pd
    df = pd.read_csv(Path(harness) / "phases.csv", dtype={"reasoning": str, "generated_text": str})
    df = df.fillna({"reasoning": "", "generated_text": ""})
    first = df[df.phase == 1].sort_values("question_index").prompt.iloc[0]
    assert render(tok, first, thinking, False) == json.loads((Path(harness) / "params.json").read_text())[
        "rendered_example"], f"{harness}: rendered prompt differs from the harness run's"
    return {p: df[df.phase == p].set_index("question_index").sort_index() for p in (1, 2)}


def decision_row(phase, q, h, lp, cond, base):
    """One output row: digit log-probs 1-5, decision = argmax over the phase's valid digits."""
    valid = 5 if phase == 2 else 4
    lp = [float(x) for x in lp]
    dec = 1 + max(range(valid), key=lambda d: lp[d])
    r = h[phase].loc[q]
    return dict(question_index=q, phase=phase, **cond, **{f"lp_{d + 1}": lp[d] for d in range(5)},
                digit_mass=sum(math.exp(x) for x in lp[:valid]), decision=dec, unsteered_decision=base,
                final_answer=int(r.final_answer), gt_position=int(r.gt_position), p1_correct=int(h[1].is_correct[q]),
                is_nota=int(dec == 5), is_correct=int(dec == r.gt_position))


def check_decisions(rows, min_share=0.99):
    """The unsteered digit argmax at the decision position reproduces the harness final_answer: Phase 2 on at least
    min_share of items, else stop; Phase 1 printed only (its content can be prose)."""
    import numpy as np
    share = {}
    for p in (2, 1):
        rs = [r for r in rows if r["phase"] == p]
        share[p] = np.mean([r["decision"] == r["final_answer"] for r in rs]) if rs else np.nan
        print(f"  unsteered decision = harness final_answer, Phase {p}: {share[p]:.3f} of {len(rs)} items", flush=True)
    assert share[2] >= min_share, f"decision readout reproduces only {share[2]:.3f} of Phase 2 answers"


def run_decision(model, tok, run, cfg):
    """Trace held fixed: the harness run's Phase 1 / 2 traces re-tokenized after the checkpoint's own template, the
    decision position = trace_positions' answer position (its output is the first content token).
    (A) construction: residual at the decision position of every non-truncated Phase 1 trace not in eval ->
        build_decision -> vectors.pt; (unsteered) digit readout per eval item, faithfulness check;
    (B) Phase 2, all vectors at cfg["layers"] x cfg["alphas"] (random_0..9 at DECISION_RANDOM_ALPHAS), only the decision
        position recomputed on the prefix cache; (C) the same on Phase 1, DECISION_VECTORS only;
    (D) Phase 2, DECISION_VECTORS at their best layer (largest swing), steered at the last 8 positions.
    Outputs decision/<pass>_<chunk>.csv (cfg["chunk"] items each, skipped if present), decision_phases.csv."""
    import numpy as np
    import pandas as pd
    import torch
    from build_vector import build_decision, write_evals
    h = harness_rows(cfg["harness"], tok, cfg["thinking"])
    layers, digit_ids = cfg["layers"], digit_token_ids(tok)
    traces = {1: {}, 2: {}}

    def trace(p, q):
        if q not in traces[p]:
            r = h[p].loc[q]
            ids, _, _, ans = trace_positions(tok, render(tok, r.prompt, cfg["thinking"], False), r)
            traces[p][q] = (ids, ans)
        return traces[p][q]

    ok = (h[1].truncated == 0) & (h[2].truncated.reindex(h[1].index) == 0)
    if (run / "eval_items.json").exists():
        evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    elif cfg.get("pre_run"):  # the pre-trace run's eval items (Think RL 2300)
        (run / "eval_items.json").write_text((Path(cfg["pre_run"]) / "eval_items.json").read_text())
        evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    else:
        evals = write_evals(run, h[1][ok].reset_index(), cfg["n_eval_cell"])
    con = [q for q in h[1].index[h[1].truncated == 0] if q not in set(evals)]

    if not (run / "vectors.pt").exists():
        verbal = pd.read_csv(Path(cfg["harness"]) / "verbal.csv").set_index("question_index")
        items = pd.DataFrame(dict(question_index=h[1].index, is_correct=h[1].is_correct, gt_position=h[1].gt_position,
                                  final_answer=h[1].final_answer, p1_truncated=h[1].truncated,
                                  p2_truncated=h[2].truncated.reindex(h[1].index), p2_final_answer=h[2].final_answer
                                  .reindex(h[1].index), confidence_midpoint=verbal.confidence_midpoint.reindex(h[1].index),
                                  confidence_valid=verbal.confidence_valid.reindex(h[1].index),
                                  verbal_truncated=verbal.truncated.reindex(h[1].index)))
        items["split"] = np.where(items.question_index.isin(evals), "eval",
                                  np.where(items.question_index.isin(con), "construction", "excluded"))
        save_csv(run / "decision_items.csv", items)
        seen, hs, t0 = {}, [], time.time()
        hooks = [decoder_layers(model)[L].register_forward_hook(
            lambda m, a, o, L=L: seen.update({L: residual(o)[0, -1].float().cpu()})) for L in layers]
        try:
            for n, q in enumerate(con):
                ids, ans = trace(1, q)
                with torch.no_grad():
                    model(input_ids=torch.tensor([ids[:ans + 1]], device=model.device), use_cache=False,
                          logits_to_keep=1)
                hs.append(torch.stack([seen[L] for L in layers]))
                if n % 100 == 0:
                    print(f"  construction {n + 1}/{len(con)}: {ans + 1} tokens, {time.time() - t0:.0f}s", flush=True)
        finally:
            for hk in hooks:
                hk.remove()
        torch.save(dict(layers=layers, question_index=con, h=torch.stack(hs, 1).half()), run / "decision_hiddens.pt")
        build_decision(run, cfg["transfer"], cfg.get("pre_vectors"))
    vecs = torch.load(run / "vectors.pt")

    def items_of(phase):
        return [q for q in evals if trace(phase, q)[1] is not None]  # Phase 1 eval traces can be truncated

    base_path = run / "decision" / "unsteered.csv"
    if not base_path.exists():
        rows = []
        for p in (2, 1):
            for q in items_of(p):
                ids, ans = trace(p, q)
                cache, snap = prefill(model, ids[:ans])
                lp = digit_lps(feed(model, cache, snap, [ids[ans]], 1, {}), digit_ids)[0]
                rows.append(decision_row(p, q, h, lp, dict(vector="none", layer=-1, alpha=0, position_mode="decision"),
                                         None))
                rows[-1]["unsteered_decision"] = rows[-1]["decision"]
        check_decisions(rows, cfg.get("min_faithful", 0.99))
        save_csv(base_path, rows)
    base = pd.read_csv(base_path).set_index(["phase", "question_index"]).decision

    alphas = [a for a in cfg["alphas"] if a != 0]
    names = [v for v in DECISION_VECTORS if v in vecs]
    controls = [f"{v}_shuffled" for v in names if f"{v}_shuffled" in vecs]
    randoms = [f"random_{s}" for s in range(10)]

    def steer_pass(name, phase, conds, mode):
        n_pos = 1 if mode == "decision" else 8
        qs, t0 = items_of(phase), time.time()
        for k in range(0, len(qs), cfg["chunk"]):
            path = run / "decision" / f"{name}_{k // cfg['chunk']:03d}.csv"
            if path.exists():
                continue
            rows = []
            for q in qs[k:k + cfg["chunk"]]:
                ids, ans = trace(phase, q)
                cache, snap = prefill(model, ids[:ans + 1 - n_pos])
                batch = rows_per_batch(snap, cfg["kv_gb"], cfg["max_rows"])
                lps = steer_conditions(model, cache, snap, ids[ans + 1 - n_pos:ans + 1], conds, vecs, digit_ids, batch)
                rows += [decision_row(phase, q, h, lp, dict(vector=v, layer=L, alpha=a, position_mode=mode),
                                      int(base[phase, q])) for (v, L, a), lp in zip(conds, lps)]
                del cache, snap
            save_csv(path, rows)
            print(f"  {name} items {k + 1}-{k + len(qs[k:k + cfg['chunk']])}/{len(qs)}: {len(conds)} conditions each, "
                  f"{time.time() - t0:.0f}s", flush=True)

    steer_pass("p2", 2, [(v, L, a) for v in names + controls for L in layers for a in alphas]
               + [(v, L, a) for v in randoms for L in layers for a in DECISION_RANDOM_ALPHAS], "decision")
    steer_pass("p1", 1, [(v, L, a) for v in names for L in layers for a in alphas], "decision")
    p2 = pd.concat([pd.read_csv(f) for f in sorted((run / "decision").glob("p2_*.csv"))])
    nota = p2.groupby(["vector", "layer", "alpha"]).is_nota.mean()
    best = {v: max(layers, key=lambda L: nota[v, L, -2] - nota[v, L, 2]) for v in names}
    (run / "decision_best_layers.json").write_text(json.dumps(best, indent=1))
    print(f"best layer per vector (largest swing): {best}", flush=True)
    steer_pass("last8", 2, [(v, best[v], a) for v in names for a in alphas], "last8")
    concat(run, "decision")


# ---- Modal ---------------------------------------------------------------------------------

def run_dir(cfg):
    return Path("/results") / f"steer-{cfg['model'].split('/')[-1]}-{cfg['tag']}"


@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], timeout=8 * 60 * 60,
              memory=65536, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def stage(cfg: dict) -> str:
    import torch
    import transformers
    model, tok = load_model(cfg["model"])
    cache.commit()
    run = run_dir(cfg)
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    {"notrace": run_notrace, "gate": run_gate, "reason": run_reason, "pretrace": run_pretrace,
     "trace_diag": run_trace_diag, "decision": run_decision}[cfg["stage"]](
        model, tok, run, cfg)
    name = cfg["stage"] if cfg["stage"] != "reason" else f"reason_L{cfg['layer']}_{cfg['vector']}_T{cfg['temperature']:g}"
    (run / f"{name}_params.json").write_text(json.dumps(
        {**cfg, "minutes": round((time.time() - t0) / 60, 1), "torch": torch.__version__,
         "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name()}, indent=2))
    results.commit()
    return f"{cfg['stage']} done -> {RESULTS_VOLUME}/{run.name}"


def spawn(gpu, **cfg):
    # spawn, don't wait: a client blocked on .remote() cancels the run if it crashes (see abstention_modal.main)
    call = stage.with_options(gpu=gpu).spawn(cfg)
    print(f"spawned {cfg['stage']} steer-{cfg['model'].split('/')[-1]}-{cfg['tag']}: {call.object_id}")


@app.local_entrypoint()
def notrace(model: str, thinking: str, tag: str = "main", n: int = 1000, gpu: str = "H200", batch: int = 32,
            questions: str = "popqa", answer_prefix: str = "", chat_template_from: str = ""):
    assert not answer_prefix or thinking == "native", "--answer-prefix follows the force-closed think block"
    spawn(gpu, stage="notrace", model=model, thinking=thinking, tag=tag, n=n, batch=batch, questions=questions,
          answer_prefix=answer_prefix, chat_template_from=chat_template_from)


@app.local_entrypoint()
def gate(model: str, thinking: str, tag: str = "main", gpu: str = "H200", batch: int = 32, questions: str = "popqa",
         answer_prefix: str = "", chat_template_from: str = "", plan: str = "", layers: str = "16,20,24,28,32",
         alphas: str = ""):
    """--plan stages: STEERING-STAGES-SPEC.md Step 1 sub-steps 2-4 (--layers: L* candidates); --alphas overrides the
    real vector's doses (default: -2..2, or -8..8 with --plan stages)."""
    assert not answer_prefix or thinking == "native", "--answer-prefix follows the force-closed think block"
    assert plan in ("", "stages"), "--plan stages or nothing"
    spawn(gpu, stage="gate", model=model, thinking=thinking, tag=tag, batch=batch, questions=questions,
          answer_prefix=answer_prefix, chat_template_from=chat_template_from, plan=plan,
          layers=[int(L) for L in layers.split(",")], alphas=[int(a) for a in alphas.split(",")] if alphas else [])


@app.local_entrypoint()
def pretrace(model: str, thinking: str, harness_tag: str, tag: str = "main", gpu: str = "H200", batch: int = 32,
             questions: str = "popqa"):
    assert thinking in ("native", "on"), "the pre-trace position needs a thinking checkpoint"
    spawn(gpu, stage="pretrace", model=model, thinking=thinking, tag=tag, harness_tag=harness_tag,
          harness=f"/results/{harness_tag}", batch=batch, questions=questions)


@app.local_entrypoint()
def reason(model: str, thinking: str, layer: int, tag: str = "main", alphas: str = "-2,-1,0,1,2",
           positions: str = "think,start,post", vector: str = "real", temperature: float = 0.0, seed: int = 42,
           n: int = 300, budget: int = 4096, gpu: str = "H200", batch: int = 32, questions: str = "popqa"):
    assert thinking in ("native", "on"), "reasoning mode needs a thinking checkpoint"
    spawn(gpu, stage="reason", model=model, thinking=thinking, tag=tag, layer=layer,
          alphas=[int(a) for a in alphas.split(",")], positions=positions.split(","), vector=vector,
          temperature=temperature, seed=seed, n=n, budget=budget, batch=batch, questions=questions)


@app.local_entrypoint()
def trace_diag(model: str, thinking: str, tag: str = "main", condition: str = "unsteered_T0.6",
               layers: str = "24,40,48,56", gpu: str = "H200"):
    spawn(gpu, stage="trace_diag", model=model, thinking=thinking, tag=tag, condition=condition,
          layers=[int(L) for L in layers.split(",")])


@app.local_entrypoint()
def decision(model: str, harness_tag: str, thinking: str = "native", tag: str = "decision",
             transfer_run: str = "steer-Olmo-3.1-32B-Instruct-main", pre_run: str = "",
             layers: str = "16,20,24,28,32,36,40,44,48", alphas: str = "-16,-8,-4,-2,-1,1,2,4,8,16", gpu: str = "H200",
             n_eval_cell: int = 150, chunk: int = 20, kv_gb: float = 40.0, max_rows: int = 256):
    """--pre-run: pre-trace run whose `real` is V_pre and whose eval_items.json is reused (Think RL 2300).
    --kv-gb: memory for the per-row prefix cache copies (32B bf16 weights take ~64 GB of the H200's 141)."""
    assert thinking in ("native", "on"), "the decision point follows a reasoning trace"
    spawn(gpu, stage="decision", model=model, thinking=thinking, tag=tag, harness_tag=harness_tag,
          harness=f"/results/{harness_tag}", transfer_run=transfer_run, transfer=f"/results/{transfer_run}/vectors.pt",
          pre_run=f"/results/{pre_run}" if pre_run else "",
          pre_vectors=f"/results/{pre_run}/vectors.pt" if pre_run else "",
          layers=[int(L) for L in layers.split(",")], alphas=[int(a) for a in alphas.split(",")],
          n_eval_cell=n_eval_cell, chunk=chunk, kv_gb=kv_gb, max_rows=max_rows)
