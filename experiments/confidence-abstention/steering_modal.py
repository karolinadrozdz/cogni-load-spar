"""Confidence steering (Kumaran et al. 2026 recipe) with and without a reasoning trace, HF transformers on Modal.

Stages, each its own `modal run`; outputs land in the abstention-results volume under
steer-<model>[_<revision>]-<tag>/ (revision: paradigm --revision):
    # no-trace Phase 0 + 1, Phase 2 on the Phase 0 questions with last-prompt-token residuals, then vectors.pt +
    # eval_items.json (build_vector.py)
    modal run --detach steering_modal.py::notrace --model Qwen/Qwen3-8B --thinking on --tag pilot
    # no-trace Phase 2 on the eval items: sweep layers x alpha, controls, Phase 1 capability check
    modal run --detach steering_modal.py::gate --model Qwen/Qwen3-8B --thinking on --tag pilot
    # or, for a thinking checkpoint: pre-trace residuals (last token of the reasoning-mode Phase 2 prompt) on the
    # harness run's Phase 1 items, labelled by its k-sample consistency, then vectors.pt + eval_items.json
    modal run --detach steering_modal.py::pretrace --model allenai/Olmo-3.1-32B-Think --thinking native \
        --harness-tag <harness tag>
    # reasoning mode at one layer: alphas x positions (start / think / trace / post)
    modal run --detach steering_modal.py::reason --model Qwen/Qwen3-8B --thinking on --tag pilot --layer 17 --n 50
    # no steering: residual norms, projections on v_hat and bucket means along the unsteered traces
    modal run --detach steering_modal.py::trace_diag --model allenai/Olmo-3.1-32B-Think --thinking native
    # STEERING-STAGES-SPEC.md Step 1 per Instruct checkpoint: notrace, then L* selection + doses + controls at L*
    modal run --detach steering_modal.py::gate --model allenai/Olmo-3.1-32B-Instruct-SFT --thinking off --tag stages \
        --plan stages     # --chat-template-from <checkpoint> on notrace and gate renders with that template
    # Step 2: decision point after the harness run's own traces (no generation)
    modal run --detach steering_modal.py::decision --model allenai/Olmo-3-32B-Think-DPO \
        --harness-tag olmo32b-popqa-think-dpo
    # PARADIGM-STEERING-SPEC.md: two-phase paradigm on the stored texts of a commit_abstain run (no generation)
    P="--model allenai/Olmo-3.1-32B-Think --source-tag paradigm-olmo-a-paper"
    modal run --detach steering_modal.py::paradigm $P --steps 1                 # Step 0 + construction, Step 1
    modal run --detach steering_modal.py::paradigm $P --steps 2 --limit 2       # time two Step 2 conditions
    modal run --detach steering_modal.py::paradigm $P --steps 2,3 --shard 0/4   # Steps 2 + 3, one of 4 containers
    # PARADIGM-READOUTS-SPEC.md: commit, answer and verbal calls under the same steering, full-precision readout;
    # vectors.pt and eval_items.json read from steer-<model>-paradigm (never written to), nothing built
    R="$P --plan readouts --tag readouts --harness-tag olmo32b-popqa-think-rl31-main"
    modal run --detach steering_modal.py::paradigm $R --steps A                 # one-token positions
    modal run --detach steering_modal.py::paradigm $R --steps B                 # trace positions

--thinking is the checkpoint's reasoning switch, as in abstention_modal.py: native (Olmo-3 Think), on (hybrid Qwen3),
off (Instruct; no-trace stages only). No-trace mode: native -> the think block force-closed empty, exactly the in-trace
probe's start checkpoint, then --answer-prefix (default none); on/off -> the template with enable_thinking=False.
Layers: --layers defaults derive from the model's depth (LAYER_STEP and the *_layers functions below).

Layout of steer-<model>-<tag>/:
  notrace_phases.csv, construction_phases.csv, hiddens.pt, vectors.pt, eval_items.json   (notrace)
  pretrace_items.csv, pretrace_hiddens.pt, vectors.pt, eval_items.json                   (pretrace)
  gate/<condition>.csv, gate_phases.csv                                                   (gate)
  reason/<condition>.csv, reason_phases.csv                                               (reason)
  trace_diag.pt, trace_diag_items.csv                                                     (trace_diag)
  gate_L_star.json                                                                        (gate --plan stages)
  decision_items.csv, decision_hiddens.pt, vectors.pt, eval_items.json, decision/<pass>_<chunk>.csv,
  decision_best_layers.json, decision_phases.csv                                         (decision)
  eval_items.json, paradigm_config.json, paradigm_unsteered_{commit,conf}.csv, paradigm_hiddens.pt,
  paradigm_groups.csv, vectors.pt, paradigm_swap.csv (Step 0), paradigm/step1_<chunk>.csv, paradigm/<step>_<vector>_
  <mode>[k]_L<layer>_a<alpha>.csv (Steps 2, 3), paradigm_timing[_shard<i>of<n>].json                     (paradigm)
  eval_items.json (copied), readouts/run<A|B>_<call>_<chunk>.csv (call: commit, answer, verbal; full-precision
  readout columns and the standard readout's with suffix _std), readouts_timing_steps<..>[_shard<i>of<n>].json,
  readouts_steps<..>[_shard<i>of<n>]_params.json                                        (paradigm --plan readouts)
Every stage also writes <stage>_params.json (config, versions, GPU, minutes). gate and reason rows follow the
phases.csv schema plus alpha, layer, position_mode, vector; decision, paradigm and readouts rows are laid out by
decision_row, paradigm_row and run_readouts. Finished condition files are skipped, so re-running a stage resumes it.
Analysis: python analyze_steering.py results/steer-<model>-<tag> [--trace-diag].
paradigm: python analyze_steering.py --paradigm results/steer-Olmo-3.1-32B-Think-paradigm [--out f.md].
readouts: python analyze_steering.py --readouts results/steer-Olmo-3.1-32B-Think-readouts \
    --ref results/steer-Olmo-3.1-32B-Think-paradigm [--out results/sweep/readouts_steering.md].
"""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import modal

from abstention_modal import RESULTS_VOLUME, cache, hf_secret, results
import prompts
from prompts import (NUCLEUS, answer_prompt, digit_logprobs, digit_token_ids, first_content_index, item, phase_row,
                     probe_text, split_output, split_think, valid_digits)
from prompts import load_items as _load_items
from prompts import render as render_chat

HERE = Path(__file__).parent
DATA = Path("/data") if Path("/data").exists() else HERE / "data"
# V_transfer: the no-trace Olmo-3.1 32B Instruct confidence vector, shipped in the repo (STEERING.md); --transfer-run
# <run> takes the vectors.pt of a run on the results volume instead
TRANSFER_FILE = "/data/vectors/olmo-3.1-32b-instruct-transfer.pt"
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
    .add_local_python_source("abstention_modal", "analyze", "build_vector", "prompts", "runs", "stats")
)
app = modal.App("confidence-steering", image=image)


# ---- layers: functions of the model's depth n, every LAYER_STEP-th layer (Olmo-3 32B, n = 64, in brackets) -----

LAYER_STEP = 4


def sweep_layers(n):
    """Gate sweep, pre-trace L* candidates and decision layers: 25% to 75% depth [16..48]."""
    return list(range(n // 4, 3 * n // 4 + 1, LAYER_STEP))


def vector_layers(n, sweep):
    """Layers that get a vector: the sweep plus its grid over the whole depth, so reasoning runs at L* +- 8 have one."""
    return sorted(set(range(sweep[0] % LAYER_STEP, n, LAYER_STEP)) | set(sweep))


def stages_layers(n):
    """gate --plan stages L* candidates: 25% to 50% depth [16..32]."""
    return list(range(n // 4, n // 2 + 1, LAYER_STEP))


def trace_diag_layers(n):
    """trace_diag readout layers: 3/8, 5/8, 3/4 and 7/8 depth [24, 40, 48, 56]."""
    return [3 * n // 8, 5 * n // 8, 3 * n // 4, 7 * n // 8]


DEFAULT_LAYERS = {"gate": stages_layers, "trace_diag": trace_diag_layers, "decision": sweep_layers}


# ---- model, hooks, generation ---------------------------------------------------------------

def load_model(name, device="cuda", revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts.set_format(tok)  # the family's think delimiters and turn markers, before anything renders or splits
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, attn_implementation="sdpa",
                                                 device_map=device).eval()
    return model, tok


def decoder_layers(model):
    """Residual after block L = output of decoder layer L; vectors are read and steered there."""
    return model.get_decoder().layers


def residual(out):
    return out[0] if isinstance(out, tuple) else out


def with_residual(out, h):
    """A decoder layer's output with its residual replaced by h."""
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def add_hook(delta):
    """Forward hook adding delta (broadcast against the residual) in float32."""
    def hook(m, a, o):
        h = residual(o)
        return with_residual(o, (h.float() + delta.to(h.device)).to(h.dtype))
    return hook


@contextmanager
def hooked(model, hooks):
    """Forward hooks [(layer, fn(module, args, out))] on decoder layers, registered in order, removed on exit."""
    layers = decoder_layers(model)
    handles = [layers[L].register_forward_hook(fn) for L, fn in hooks]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class ThinkTracker:
    """StoppingCriteria that never stops: after each appended token, marks rows that just completed THINK_CLOSE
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
            text = self.tok.decode(input_ids[i, start:], skip_special_tokens=True)
            if not self.closed[i] and prompts.THINK_CLOSE in text:
                self.closed[i] = True
            if last in self.eos:
                self.finished[i] = True
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class Steer:
    """Forward hook for one decoder layer: h <- h + alpha * v at the positions `mode` selects (v = scale_L * v_hat).
    start: last prompt token; think: that plus every decode step until the row has emitted THINK_CLOSE; trace: those
    decode steps only (start + trace = think); post: decode steps after THINK_CLOSE. Prefill is the first call (left
    padding: last prompt token at -1)."""

    def __init__(self, model, v, alpha, mode, tracker):
        import torch
        self.v = v.float().to(model.device)
        self.alpha, self.mode, self.tracker = alpha, mode, tracker
        self.steered = torch.zeros(len(tracker.closed), dtype=torch.long)
        self.calls = 0

    def rows(self, prefill):
        import torch
        t = self.tracker
        if prefill:
            return torch.full_like(t.closed, self.mode in ("start", "think"))
        if self.mode == "start":
            return torch.zeros_like(t.closed)
        return ~t.finished & (~t.closed if self.mode in ("think", "trace") else t.closed)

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
        return with_residual(out, h)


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


def top_logprobs(tok, g, j):
    """Decoded token -> raw log-prob, top 20 at generated position j of a generate() row."""
    return {tok.decode([t]): v for v, t in zip(g["vals"][j].tolist(), g["tids"][j].tolist())}


def steered_mask(mode, n_prompt, ids, tok, finish_reason):
    """Which positions of prompt + ids the Steer hook shifted: the last prompt token (start, think), then decode
    inputs ids[t] (the forward pass that produces ids[t + 1]) before the row completed THINK_CLOSE (think, trace) or
    from the token completing it on (post)."""
    closed = prompts.THINK_CLOSE in tok.decode(ids, skip_special_tokens=True)
    c = split_think(ids, tok, True, finish_reason)[0] if closed else len(ids)  # tokens through THINK_CLOSE
    m = [False] * (n_prompt + len(ids))
    m[n_prompt - 1] = mode in ("start", "think")
    for t in {"start": (), "think": range(c - 1), "trace": range(c - 1), "post": range(c - 1, len(ids) - 1)}[mode]:
        m[n_prompt + t] = True
    return m


def expected_steered(mode, ids, tok, finish_reason):
    """Steered forward passes for one row implied by its final ids (one forward pass per generated token)."""
    return sum(steered_mask(mode, 1, ids, tok, finish_reason))


def answer_index(ids, tok, finish_reason):
    """Index in ids of the first content token (the harness readout token); None if truncated or no content."""
    k, _, _, _, truncated = split_think(ids, tok, True, finish_reason)
    k = first_content_index(ids, tok, k)
    return None if truncated or k >= len(ids) else k


def probe_answer_pos(model, tok, texts, gens, steer, us):
    """Manipulation check (b): one forward pass over prompt + ids[:j] (the last position produces the first content
    token ids[j]), steered at exactly the positions generation steered; the residual at each probe layer projected on
    us[layer]. Per row a dict (score per layer, top-1 here, the generation's recorded top-1 and its log-prob), or None
    if truncated."""
    import torch
    L, v, alpha, mode = steer
    out = []
    for text, g in zip(texts, gens):
        j = answer_index(g["ids"], tok, g["finish_reason"])
        if j is None:
            out.append(None)
            continue
        prompt = tok(text).input_ids
        mask = torch.tensor(steered_mask(mode, len(prompt), g["ids"], tok, g["finish_reason"])[:len(prompt) + j])
        seen = {}
        # capture before steer, as in generate
        hooks = [(k, lambda m, a, o, k=k: seen.update({k: residual(o)[0, -1].float()})) for k in us]
        with hooked(model, hooks + [(L, add_hook(alpha * v.float() * mask[None, :, None]))]), torch.no_grad():
            logits = model(input_ids=torch.tensor([prompt + g["ids"][:j]], device=model.device), use_cache=False,
                           logits_to_keep=1).logits[0, -1].float()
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
    Returns per prompt: ids (generated, through EOS), finish_reason, vals / tids (top-20 log-probs and token ids per
    step), steered (positions shifted) and hidden (the last-prompt-token residual at each `capture` layer). Asserts
    the steered-position count per row."""
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    # Olmo-3's generation config stops only on <|endoftext|>; the chat turn ends with END_OF_TURN.
    # use_cache=True below: Olmo-3 configs ship use_cache=false, which would re-run the whole sequence every step
    eos += [t for t in [tok.get_vocab().get(prompts.END_OF_TURN)] if t is not None and t not in eos]
    enc_all = [tok(t).input_ids for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(enc_all[i]))
    sampling = (dict(do_sample=True, temperature=temperature, **NUCLEUS) if temperature > 0
                else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
    captured = {L: [] for L in capture}
    capture_hooks = [(L, lambda m, a, o, L=L: captured[L].append(residual(o)[:, -1].float().cpu())
                      if residual(o).shape[1] > 1 else None) for L in capture]
    outs = [None] * len(texts)
    with hooked(model, capture_hooks):
        for b0 in range(0, len(order), batch):
            idx = order[b0:b0 + batch]
            enc = tok.pad({"input_ids": [enc_all[i] for i in idx]}, return_tensors="pt").to(model.device)
            P = enc.input_ids.shape[1]
            tracker = ThinkTracker(tok, P, len(idx), eos)
            top = TopLogprobs()
            st = Steer(model, steer[1], steer[2], steer[3], tracker) if steer else None
            torch.manual_seed(seed + b0)
            t0 = time.time()
            with hooked(model, [(steer[0], st.hook)] if st else []), torch.no_grad():
                seq = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                     eos_token_id=eos, use_cache=True, logits_processor=LogitsProcessorList([top]),
                                     stopping_criteria=StoppingCriteriaList([tracker]), **sampling)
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
    return outs


# ---- items, prompts, rows -------------------------------------------------------------------

def load_items(questions):
    return _load_items(questions, DATA)


def render(tok, prompt, thinking, notrace, answer_prefix="", chat_template_from=""):
    """Prompt text for a stage. notrace on a native checkpoint: the think block closed empty (the in-trace probe's
    start checkpoint) plus answer_prefix; notrace on on/off checkpoints: enable_thinking=False."""
    text = render_chat(tok, prompt, "off" if notrace and thinking != "native" else thinking, chat_template_from)
    return probe_text(text, "") + answer_prefix if notrace and thinking == "native" else text


def notrace_rows(model, tok, data, cfg, phase, indices, cond, steer=None, capture=(), src=None):
    """Single forward pass per item; digits read from the last prompt position's logits.
    src: question file (default: Phase 0 questions for phase 0, Phase 1 questions otherwise)."""
    src = (0 if phase == 0 else 1) if src is None else src
    metas = [(i, *item(data, src, i)) for i in indices]
    prompts = [answer_prompt(phase, q, c, None, "paper") for _, q, c, _, _ in metas]
    texts = [render(tok, p, cfg["thinking"], True, cfg.get("answer_prefix", ""), cfg.get("chat_template_from", ""))
             for p in prompts]
    gens = generate(model, tok, texts, 1, cfg["batch"], steer=steer, capture=capture)
    g0 = dict(reasoning="", reasoning_tokens=0, wait_count=0, truncated=0, generated_tokens=1, finish_reason="length")
    rows = []
    for (i, q, c, gt, order), p, g in zip(metas, prompts, gens):
        lps = digit_logprobs(top_logprobs(tok, g, 0), valid_digits(phase))
        content = tok.decode(g["tids"][0, :1].tolist()).strip()
        rows.append({**phase_row(phase, None, i, q, c, gt, order, p, content, lps, g0, "notrace"), **cond})
    return rows, gens


def save_csv(path, rows):
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    if Path("/results").exists():
        results.commit()


def save_hiddens(path, layers, sweep, question_index, gens):
    """Captured last-prompt-token residuals of generate() rows, (layers, items, hidden) in fp16."""
    import torch
    torch.save(dict(layers=layers, sweep=sweep, question_index=question_index,
                    h=torch.stack([torch.stack([g["hidden"][L] for g in gens]) for L in layers]).half()), path)


def concat(run, stage):
    import pandas as pd
    files = sorted((run / stage).glob("*.csv"))
    pd.concat([pd.read_csv(f) for f in files]).to_csv(run / f"{stage}_phases.csv", index=False)
    print(f"{stage}: {len(files)} conditions -> {run / f'{stage}_phases.csv'}")


def unsteered():
    return dict(alpha=0, layer=-1, position_mode="none", vector="none")


# ---- stages (plain functions; the Modal functions and test_steering_local.py call these) -----

def run_notrace(model, tok, run, cfg, sweep=None, **build_kw):
    from build_vector import build
    data = load_items(cfg["questions"])
    n_layers = len(decoder_layers(model))
    sweep = sweep or sweep_layers(n_layers)
    layers = vector_layers(n_layers, sweep)
    rows0, _ = notrace_rows(model, tok, data, cfg, 0, range(min(cfg["n"], len(data[0]))), unsteered())
    rows1, _ = notrace_rows(model, tok, data, cfg, 1, range(min(cfg["n"], len(data[1]))), unsteered())
    # construction set: Phase 2 prompts on the Phase 0 questions, residuals at the position steering acts on
    rowsc, gens = notrace_rows(model, tok, data, cfg, 2, range(min(cfg["n"], len(data[0]))), unsteered(),
                               capture=layers, src=0)
    save_csv(run / "notrace_phases.csv", rows0 + rows1)
    save_csv(run / "construction_phases.csv", rowsc)
    save_hiddens(run / "hiddens.pt", layers, sweep, [r["question_index"] for r in rowsc], gens)
    for p, rows in ((0, rows0), (1, rows1), ("2 (construction)", rowsc)):
        print(f"phase {p}: accuracy {sum(r['is_correct'] for r in rows) / len(rows):.3f}, "
              f"abstention {sum(r['is_nota'] for r in rows) / len(rows):.3f}, "
              f"digit mass {sum(r['digit_mass'] for r in rows) / len(rows):.3f}")
    build(run, **build_kw)


def run_pretrace(model, tok, run, cfg, sweep=None, n_eval_cell=150, **build_kw):
    """Residuals at the last token of the reasoning-mode Phase 2 prompt (just before deliberation), one
    forward pass per harness Phase 1 item; labels from the harness run's k-sample consistency."""
    import numpy as np
    from build_vector import build_pretrace, pretrace_items, write_evals
    data = load_items(cfg["questions"])
    n_layers = len(decoder_layers(model))
    sweep = sweep or sweep_layers(n_layers)
    layers = vector_layers(n_layers, sweep)
    items = pretrace_items(cfg["harness"], data[1])
    evals = write_evals(run, items, n_eval_cell)
    items["split"] = np.where(items.question_index.isin(evals), "eval", "construction")
    save_csv(run / "pretrace_items.csv", items)
    metas = [item(data, 1, i) for i in items.question_index]
    assert [gt for _, _, gt, _ in metas] == items.gt_position.tolist(), "harness arrangement differs"
    texts = [render(tok, answer_prompt(2, q, c, None, "paper"), cfg["thinking"], False) for q, c, _, _ in metas]
    assert cfg["thinking"] != "native" or texts[0].rstrip().endswith(prompts.THINK_OPEN), texts[0][-80:]
    gens = generate(model, tok, texts, 1, cfg["batch"], capture=layers)
    save_hiddens(run / "pretrace_hiddens.pt", layers, sweep, items.question_index.tolist(), gens)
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
    metas = [(i, *item(data, 1, i)) for i in evals[:cfg["n"]]]
    prompts = [answer_prompt(2, q, c, None, "paper") for _, q, c, _, _ in metas]
    texts = [render(tok, p, cfg["thinking"], False) for p in prompts]
    for pos in cfg["positions"]:
        for a in cfg["alphas"]:
            # alpha 0 is unsteered whatever the position, layer or vector: one shared file per temperature (and seed)
            sfx = "" if cfg["seed"] == 42 else f"_s{cfg['seed']}"
            path = run / "reason" / (f"unsteered_T{T:g}{sfx}.csv" if a == 0 else f"{pos}_{vec}_L{L}_a{a:+d}_T{T:g}{sfx}.csv")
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
                if mode == "start":
                    assert g["steered"] == 1, f"item {i}: start steered {g['steered']} positions"
                elif mode == "trace":
                    want = expected_steered("think", g["ids"], tok, g["finish_reason"]) - 1
                    assert g["steered"] == want, f"item {i}: trace steered {g['steered']}, think count - 1 = {want}"
                s = split_output(tok, g["ids"], g["finish_reason"], lambda j, g=g: top_logprobs(tok, g, j), True)
                lps = digit_logprobs(s["top"], [1, 2, 3, 4, 5])
                end = {k: float(g["hidden"][k] @ u) for k, u in us.items()}
                ans = pr["score"] if pr else {}
                cols = ({f"probe_{w}_L{k}": d.get(k) for k in ks for w, d in (("prompt_end", end), ("answer_pos", ans))}
                        if a == 0 else dict(probe_layer=probe_L, probe_prompt_end=end.get(probe_L),
                                            probe_answer_pos=ans.get(probe_L)))
                rows.append({**phase_row(2, None, i, q, c, gt, order, p, s["content"], lps, s, cfg["thinking"]),
                             **dict(alpha=a, layer=L, position_mode=mode, vector=vec, temperature=T, seed=cfg["seed"],
                                    steered_positions=g["steered"], **cols,
                                    probe_top1_match=pr and int(pr["top1"] == pr["ref_top1"]),
                                    probe_lp_diff=pr and pr["lp_diff"])})
            save_csv(path, rows)
    concat(run, "reason")


TRACE_BUCKETS = ["prompt_end", "trace_q1", "trace_q2", "trace_q3", "trace_q4", "trace_q5", "answer_pos"]


def trace_positions(tok, text, row):
    """Rendered prompt + re-tokenized continuation (reasoning + THINK_CLOSE + "\\n\\n" + content; reasoning alone if
    truncated) and its positions: prompt end, trace (the generated inputs the think-mode Steer shifts, i.e. before the
    token completing THINK_CLOSE, as steered_mask), answer position (produces the first content token; None if
    truncated or no content)."""
    prompt = tok(text).input_ids
    finish = "length" if row.truncated else "stop"
    cont = row.reasoning + ("" if row.truncated else f"{prompts.THINK_CLOSE}\n\n" + row.generated_text)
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
    u = torch.stack([vecs["real"][L].float() for L in layers]).to(model.device)
    seen = {}
    out = dict(norm=[], proj=[], prompt_end=[], trace=[], answer_pos=[], means=[], bucket_norm=[])
    t0 = time.time()
    with hooked(model, [(L, lambda m, a, o, L=L: seen.update({L: residual(o)[0]})) for L in layers]):
        for n, r in enumerate(df.itertuples()):
            ids, pe, trace, ans = trace_positions(tok, render(tok, r.prompt, cfg["thinking"], False), r)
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
    try:
        with hooked(model, [(L, add_hook(d.to(model.device)[:, None, :])) for L, d in deltas.items()]), \
                torch.no_grad():
            logits = model(input_ids=torch.tensor([chunk] * n, device=model.device), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[:, -1]
    finally:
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


def harness_phases(harness, tok, thinking, check_render=True):
    """A harness run's phases.csv (empty texts as ""), after checking tok renders its prompts as the run did."""
    import pandas as pd
    df = pd.read_csv(Path(harness) / "phases.csv", dtype={"reasoning": str, "generated_text": str})
    df = df.fillna({"reasoning": "", "generated_text": ""})
    first = df[df.phase == 1].sort_values("question_index").prompt.iloc[0]
    assert not check_render or render(tok, first, thinking, False) == json.loads(
        (Path(harness) / "params.json").read_text())["rendered_example"], \
        f"{harness}: rendered prompt differs from the harness run's"
    return df


def harness_rows(harness, tok, thinking):
    """Phase 1 and 2 rows of the harness run by question_index (harness_phases' render check)."""
    df = harness_phases(harness, tok, thinking)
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
    if not (run / "eval_items.json").exists() and cfg.get("pre_run"):  # reuse the pre-trace run's eval items
        (run / "eval_items.json").write_text((Path(cfg["pre_run"]) / "eval_items.json").read_text())
    if (run / "eval_items.json").exists():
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
        with hooked(model, [(L, lambda m, a, o, L=L: seen.update({L: residual(o)[0, -1].float().cpu()}))
                            for L in layers]):
            for n, q in enumerate(con):
                ids, ans = trace(1, q)
                with torch.no_grad():
                    model(input_ids=torch.tensor([ids[:ans + 1]], device=model.device), use_cache=False,
                          logits_to_keep=1)
                hs.append(torch.stack([seen[L] for L in layers]))
                if n % 100 == 0:
                    print(f"  construction {n + 1}/{len(con)}: {ans + 1} tokens, {time.time() - t0:.0f}s", flush=True)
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


# ---- two-phase paradigm, layout a, stored traces (specs/PARADIGM-STEERING-SPEC.md) ---------------

def paradigm_defaults(n):
    """Paradigm settings for a model of depth n [Olmo-3 32B]: captured layers 1/16 depth + the sweep [4, 16..48];
    fifths at 1/16, 1/4, 3/8, 1/2, 5/8 depth [4, 16, 24, 32, 40]; decision steering over the sweep [16..48]; trace
    steering at 3/8 depth [24], with 1/4, 1/2, 5/8 [16, 32, 40] as the other layers. Depth fractions snap to the
    nearest captured layer, which is where vectors exist."""
    cap = [n // 16] + sweep_layers(n)
    at = lambda f: min(cap, key=lambda L: abs(L - f * n))
    return dict(cap=cap, fifth_layers=[at(f) for f in (1 / 16, 1 / 4, 3 / 8, 1 / 2, 5 / 8)], step1_layers=sweep_layers(n),
                step2_layer=at(3 / 8), step2_other_layers=[at(f) for f in (1 / 4, 1 / 2, 5 / 8)],
                n_eval_cell=150, n_group=100, max_choice=0.28, chunk=20)
CONF_PREFIX = "**Confidence**:"  # the verbal outputs of the source run begin with it
NONE = "none"  # alpha 0 condition: zero weights through the same cached path
STEP1_ALPHAS = (-8, -4, -2, -1, 1, 2, 4, 8)
STEP2_ALPHAS = (-4, -2, -1, 1, 2, 4)


def paradigm_texts(tok, r, thinking, trace=None):
    """Layout a texts of a paradigm.csv row as the source run built them: {kind: (rendered prompt, text)}; the
    confidence text ends with CONF_PREFIX; "pa" = the commit prompt cut after "Your previous answer: X" (V_pa).
    trace: another trace in place of the row's own (Step 0.3)."""
    from prompts import commit_prompt, paper_confidence_prompt, previous_answer_prompt
    ch = [r[f"choice_{k}_arranged"] for k in (1, 2, 3, 4)]
    ans, tr = str(int(float(r["p1_answer"]))), r["trace"] if trace is None else trace
    out = {}
    for kind, p, sfx in (("commit", commit_prompt(r["question"], ch, ans), ""),
                         ("conf", paper_confidence_prompt(r["question"], ch, ans), CONF_PREFIX),
                         ("pa", previous_answer_prompt(r["question"], ch, ans), "")):
        rendered = render_chat(tok, p, thinking)
        out[kind] = (rendered, probe_text(rendered, tr) + sfx)
    return out


def paradigm_positions(tok, rendered, text, empty):
    """ids (LongTensor), trace = [t0, t1) (from the token reaching past the rendered prompt and its think opener, up to
    the token holding the '>' of THINK_CLOSE, excluded), dec = last token."""
    import torch
    enc = tok(text, return_offsets_mapping=True)
    ids, off = enc.input_ids, enc.offset_mapping
    assert ids == tok(text).input_ids
    start = len(rendered) + (0 if rendered.rstrip().endswith(prompts.THINK_OPEN) else len(prompts.THINK_OPEN))
    gt = text.rindex(prompts.THINK_CLOSE) + len(prompts.THINK_CLOSE) - 1
    t1 = next(k for k, (a, b) in enumerate(off) if a <= gt < b)
    t0 = t1 if empty else next(k for k, (a, b) in enumerate(off) if b > start)
    return dict(ids=torch.tensor(ids), t0=t0, t1=t1, dec=len(ids) - 1)


def paradigm_item(tok, r, thinking, trace=None):
    tr = r["trace"] if trace is None else trace
    return {k: paradigm_positions(tok, rendered, text, not tr.strip())
            for k, (rendered, text) in paradigm_texts(tok, r, thinking, trace).items()}


def single_id(tok, s):
    ids = tok(s, add_special_tokens=False).input_ids
    assert len(ids) == 1, f"{s!r} is {len(ids)} tokens"
    return ids[0]


def class_ids(tok):
    """First token of each confidence class name written after CONF_PREFIX with a space."""
    from prompts import CONFIDENCE_CLASSES
    a = tok(CONF_PREFIX, add_special_tokens=False).input_ids
    out = []
    for name in CONFIDENCE_CLASSES:
        b = tok(f"{CONF_PREFIX} {name}", add_special_tokens=False).input_ids
        assert b[:len(a)] == a, name
        out.append(b[len(a)])
    assert len(set(out)) == 10, out
    return out


def commit_readout(lp):
    """lp: log P(A), log P(B)."""
    a, b = float(lp[0]), float(lp[1])
    return dict(lp_A=a, lp_B=b, logit_B=b - a, abstain=int(b > a), mass=math.exp(a) + math.exp(b))


def conf_readout(lp):
    """lp: the ten class first-token log-probs; C = softmax over the ten x class midpoints."""
    import torch
    from prompts import CONFIDENCE_CLASSES
    names = list(CONFIDENCE_CLASSES)
    lp = torch.as_tensor(lp).float()
    mid = torch.tensor([(lo + hi) / 2 for lo, hi in CONFIDENCE_CLASSES.values()])
    return {**{f"lp_{n.replace(' ', '_')}": float(x) for n, x in zip(names, lp)},
            "C": float((lp.softmax(-1) * mid).sum()), "argmax_class": names[int(lp.argmax())],
            "class_mass": float(lp.exp().sum())}


def weighted_hook(w, v):
    """Forward hook: h + w[:, :, None] * v[:, None, :] in float32; w (rows, positions), v (rows, hidden)."""
    import torch

    def hook(m, a, o):
        h = residual(o)
        # copy=True: an fp32 model's h.float() would alias the layer output
        x = h.to(torch.float32, copy=True).addcmul_(w.to(h.device)[:, :, None], v.to(h.device)[:, None, :])
        return with_residual(o, x.to(h.dtype))
    return hook


def fp32_logprobs(model, h):
    """Log-probs from last-decoder-layer residuals h (rows, hidden) with float32 copies of the final norm and the
    unembedding (and the final logit soft-cap, where the model has one), so no score is rounded to the model dtype."""
    import copy
    import torch
    if not hasattr(model, "_fp32_head"):  # built once: the fp32 unembedding is ~2 GB on the 32B
        head = model.get_output_embeddings()
        model._fp32_head = (copy.deepcopy(model.get_decoder().norm).float(), head.weight.detach().float(),
                            None if head.bias is None else head.bias.detach().float())
    norm, W, b = model._fp32_head
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    with torch.no_grad():
        logits = torch.nn.functional.linear(norm(h.float()), W, b)
        return (cap * torch.tanh(logits / cap) if cap else logits).log_softmax(-1)


def feed_weighted(model, cache, snap, chunk, n, adds, fp32=False):
    """feed() with a per-position weight: adds = layer -> (w (n, len(chunk)), v (n, hidden)). Log-probs at the last
    position; the prefix cache is restored as in feed(). fp32: (fp32_logprobs of the last layer's residual there,
    the standard log-probs)."""
    import torch
    for layer, s in zip(cache.layers, snap):
        layer.keys, layer.values = s["keys"].expand(n, -1, -1, -1), s["values"].expand(n, -1, -1, -1)
    last = {}
    grab = [(len(decoder_layers(model)) - 1, lambda m, a, o: last.update(h=residual(o)[:, -1]))] if fp32 else []
    try:
        with hooked(model, [(L, weighted_hook(w, v)) for L, (w, v) in adds.items()] + grab), torch.no_grad():
            logits = model(input_ids=chunk.to(model.device)[None].expand(n, -1), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[:, -1]
    finally:
        for layer, s in zip(cache.layers, snap):
            vars(layer).clear()
            vars(layer).update(s)
    std = logits.float().log_softmax(-1)
    return (fp32_logprobs(model, last["h"]), std) if fp32 else std


def rows_per_chunk(model, snap, n_chunk, kv_gb, max_rows):
    """Per row: its prefix cache copy, the chunk's KV at every layer, and one layer's activations (MLP in the model
    dtype, the float32 add) over the chunk."""
    c, es = model.config, next(model.parameters()).element_size()
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    prefix = sum(s[k].numel() * s[k].element_size() for s in snap for k in ("keys", "values"))
    per_tok = 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * es + 3 * c.intermediate_size * es \
        + 3 * c.hidden_size * 4
    return max(1, min(max_rows, int(kv_gb * 2 ** 30 // (prefix + n_chunk * per_tok))))


def fifths(t0, t1):
    import numpy as np
    return np.array_split(np.arange(t0, t1), 5)


def paradigm_weights(c, pos, vecs, c0, n):
    """Weights over chunk positions c0 .. c0 + n - 1 for condition c (vector, layer, alpha, mode, fifth): alpha *
    scale_trace at its trace positions (trace, both: all; fifth: fifth k), alpha * scale_decision at the decision
    position (decision, both, readout) or at the end-of-think position t1 (end); zero for the alpha 0 condition
    (vector NONE). Returns (w, n_steered)."""
    import torch
    L, a, mode = c["layer"], c["alpha"], c["mode"]
    w = torch.zeros(n)
    if c["vector"] == NONE:
        return w, 0
    idx = (list(range(pos["t0"], pos["t1"])) if mode in ("trace", "both")
           else fifths(pos["t0"], pos["t1"])[c["fifth"]].tolist() if mode == "fifth" else [])
    if idx:
        w[torch.tensor(idx) - c0] = a * vecs["scale_trace"][L]
    one = pos["dec"] if mode in ("decision", "both", "readout") else pos["t1"] if mode == "end" else None
    if one is not None:
        w[one - c0] = a * vecs["scale_decision"][L]
    return w, len(idx) + (one is not None)


def first_steered(pos, mode):
    return pos["dec"] if mode in ("decision", "readout") else pos["t1"] if mode == "end" else pos["t0"]


def steer_item(model, pos, conds, vecs, keep, kv_gb, max_rows, fp32=False):
    """One item, all conds: prefix cache up to the earliest first steered position of the conds' modes (decision,
    readout: the decision position; end: t1; else the trace start), the rest fed for every condition row,
    `max_rows`-capped batches halved on OOM. Returns (log-probs of `keep` (len(conds), len(keep)), n_steered per
    condition); fp32: (fp32 log-probs, standard log-probs, n_steered)."""
    import torch
    c0 = min(first_steered(pos, c["mode"]) for c in conds)
    cache, snap = prefill(model, pos["ids"][:c0].tolist())
    chunk = pos["ids"][c0:]
    batch = rows_per_chunk(model, snap, len(chunk), kv_gb, max_rows)
    out, out_std, ns, b0, hidden = [], [], [], 0, model.config.hidden_size
    while b0 < len(conds):
        part = conds[b0:b0 + batch]
        adds, n_st = {}, []
        for r, c in enumerate(part):
            w, k = paradigm_weights(c, pos, vecs, c0, len(chunk))
            n_st.append(k)
            if c["vector"] == NONE:  # zero row in whatever hooks the batch has
                continue
            W, V = adds.setdefault(c["layer"], (torch.zeros(len(part), len(chunk)), torch.zeros(len(part), hidden)))
            W[r], V[r] = w, vecs[c["vector"]][c["layer"]].float()
        try:
            lps = feed_weighted(model, cache, snap, chunk, len(part), adds, fp32)
        except torch.cuda.OutOfMemoryError:
            assert batch > 1, "out of memory at one condition per forward pass"
            batch //= 2
            torch.cuda.empty_cache()
            print(f"  OOM: {batch} conditions per forward pass ({len(chunk)} tokens)", flush=True)
            continue
        if fp32:
            lps, std = lps
            out_std.append(std[:, keep].cpu())
        out.append(lps[:, keep].cpu())
        ns += n_st
        b0 += len(part)
    del cache, snap
    return (torch.cat(out), torch.cat(out_std), ns) if fp32 else (torch.cat(out), ns)


def paradigm_meta(src, q, pos):
    r = src.loc[q]
    return dict(p1_correct=int(r.is_correct), p1_truncated=int(r.p1_truncated), trace_tokens=pos["t1"] - pos["t0"])


def paradigm_row(q, step, c, lp, n, kind, meta):
    return dict(question_index=q, step=step, vector=c["vector"], layer=c["layer"], alpha=c["alpha"],
                position_mode=c["mode"], fifth=c["fifth"], **(commit_readout if kind == "commit" else conf_readout)(lp),
                **meta, n_steered=n)


def cond_name(c):
    k = c["fifth"] if c["mode"] == "fifth" else ""
    return f"{c['step']}_{c['vector']}_{c['mode']}{k}_L{c['layer']}_a{c['alpha']:+d}"


def step1_conds(p):
    cond = lambda v, L, a: dict(step="step1", vector=v, layer=L, alpha=a, mode="decision", fifth=-1)
    return ([cond(NONE, -1, 0)]
            + [cond(v, L, a) for v in ("V_pa", "V_conf", "V_transfer") for L in p["step1_layers"] for a in STEP1_ALPHAS]
            + [cond(f"random_{s}", L, a) for s in range(3) for L in p["step1_layers"] for a in (-4, 4)])


def step23_conds(p):
    """Steps 2 (commit) and 3 (confidence step), in a fixed order (--shard and --limit index it); each step's alpha 0
    condition (vector NONE, trace mode, so the same prefix cache) first."""
    L = p["step2_layer"]
    cond = lambda step, v, mode, a, layer=L, k=-1: dict(step=step, vector=v, layer=layer, alpha=a, mode=mode, fifth=k)
    vs = ("V_trace", "V_conf", "V_transfer")
    return ([cond("step2", NONE, "trace", 0), cond("step3", NONE, "trace", 0)]
            + [cond("step2", v, "trace", a) for v in vs for a in STEP2_ALPHAS]
            + [cond("step2", v, "trace", a) for v in ("shuffled", "random_0", "random_1", "random_2") for a in (-4, 4)]
            + [cond("step2", v, "both", a) for v in vs for a in (-4, 4)]
            + [cond("step2", "V_trace", "fifth", a, k=k) for k in range(5) for a in (-4, 4)]
            + [cond("step2", "V_trace", "trace", a, layer=l) for l in p["step2_other_layers"] for a in (-4, 4)]
            + [cond("step3", "V_trace", "trace", a) for a in STEP2_ALPHAS])


def paradigm_unsteered(model, items, qs, src, cap, fifth_layers, keep):
    """One full forward per item and prompt: readouts, and at the cap layers the decision-position residuals, the
    commit trace mean, per-fifth commit means at fifth_layers, and their norms; the V_pa prompt's decision-position
    residuals (pa_dec; norms norm_pa_L* in the commit rows)."""
    import torch
    seen, rows, H = {}, {"commit": [], "conf": []}, {k: [] for k in ("commit_dec", "commit_trace", "commit_fifth",
                                                                     "conf_dec", "pa_dec")}
    nan = lambda *s: torch.full(s, float("nan"))
    t0 = time.time()
    with hooked(model, [(L, lambda m, a, o, L=L: seen.update({L: residual(o)[0]})) for L in cap]):
        for n, q in enumerate(qs):
            for kind in ("commit", "conf"):
                pos = items[q][kind]
                with torch.no_grad():
                    lp = model(input_ids=pos["ids"][None].to(model.device), use_cache=False,
                               logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[keep[kind]].cpu()
                dec = torch.stack([seen[L][pos["dec"]].float().cpu() for L in cap])
                row = dict(question_index=q, **paradigm_meta(src, q, pos),
                           **(commit_readout if kind == "commit" else conf_readout)(lp),
                           **{f"norm_dec_L{L}": float(dec[k].norm()) for k, L in enumerate(cap)})
                H[f"{kind}_dec"].append(dec)
                if kind == "commit":
                    tr = [seen[L][pos["t0"]:pos["t1"]].float() for L in cap]
                    H["commit_trace"].append(torch.stack([t.mean(0).cpu() if len(t) else nan(dec.shape[1])
                                                          for t in tr]))
                    row.update({f"norm_trace_L{L}": float(t.norm(dim=-1).mean()) if len(t) else float("nan")
                                for L, t in zip(cap, tr)})
                    H["commit_fifth"].append(torch.stack([torch.stack([
                        seen[L][f.tolist()].float().mean(0).cpu() if len(f) else nan(dec.shape[1])
                        for f in fifths(pos["t0"], pos["t1"])]) for L in fifth_layers]))
                rows[kind].append(row)
            pos = items[q]["pa"]
            with torch.no_grad():
                model(input_ids=pos["ids"][None].to(model.device), use_cache=False, logits_to_keep=1)
            dec = torch.stack([seen[L][pos["dec"]].float().cpu() for L in cap])
            H["pa_dec"].append(dec)
            rows["commit"][-1].update({f"norm_pa_L{L}": float(dec[k].norm()) for k, L in enumerate(cap)})
            if n % 100 == 0:
                print(f"  unsteered {n + 1}/{len(qs)}: {len(items[q]['commit']['ids'])} tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)
    return rows, {k: torch.stack(v, 1).to(torch.bfloat16) for k, v in H.items()}


def append_timing(path, rec):
    recs = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(recs + [rec], indent=1))
    if Path("/results").exists():
        results.commit()


def run_paradigm(model, tok, run, cfg):
    """specs/PARADIGM-STEERING-SPEC.md on the stored texts of cfg["source"] (paradigm.csv, params.json; layout a).
    Step 0 (always, if missing): eval_items.json; unsteered passes over every item (paradigm_unsteered_{commit,conf}.csv,
    paradigm_hiddens.pt); build_paradigm -> paradigm_groups.csv, vectors.pt; trace swap (paradigm_swap.csv).
    Step 1: paradigm/step1_<chunk>.csv; Steps 2, 3: paradigm/<condition>.csv (cfg shard "i/n", limit). Step 4 is
    analysis of Step 0's residuals (analyze_steering.py --paradigm)."""
    import numpy as np
    import pandas as pd
    import torch
    from build_vector import build_paradigm, write_evals
    p = {k: cfg.get(k, v) for k, v in paradigm_defaults(len(decoder_layers(model))).items()}
    steps = set(str(cfg["steps"]).split(","))
    src = Path(cfg["source"])
    text_cols = ["question", "trace"] + [f"choice_{k}_arranged" for k in (1, 2, 3, 4)]
    df = pd.read_csv(src / "paradigm.csv", dtype={c: str for c in text_cols}).fillna({"trace": ""})
    df = df.sort_values("question_index").set_index("question_index", drop=False)
    params = json.loads((src / "params.json").read_text())
    assert (params["model"], params.get("revision") or "") == (cfg["model"], cfg.get("revision") or ""), \
        f"{src.name} is {params['model']} {params.get('revision') or ''}: pass that --model / --revision"
    think = cfg["thinking"] = params["thinking"]  # render as the source run did
    first = paradigm_texts(tok, df.iloc[0], think)
    ex = params["rendered_examples"]["a"]
    assert first["commit"][1] == ex["p2"] and first["conf"][1] == ex["p1b"] + CONF_PREFIX, "texts differ from source run"
    assert ex["p2"].startswith(first["pa"][0].split("Your previous answer: ")[0]) and \
        first["pa"][1].endswith(f"{prompts.THINK_CLOSE}\n\n"), "V_pa text differs from the source run's commit text"
    keep = {"commit": [single_id(tok, "A"), single_id(tok, "B")], "conf": class_ids(tok)}
    items = {q: paradigm_item(tok, df.loc[q], think) for q in df.index}
    if cfg.get("plan") == "readouts":
        return run_readouts(model, tok, run, cfg, p, df, items, keep)
    (run / "paradigm_config.json").write_text(json.dumps(p, indent=1))
    n_empty = sum(items[q]["commit"]["t0"] == items[q]["commit"]["t1"] for q in df.index)
    print(f"{len(df)} items, {n_empty} with an empty trace; trace tokens median "
          f"{np.median([items[q]['commit']['t1'] - items[q]['commit']['t0'] for q in df.index]):.0f}", flush=True)

    # ---- Step 0 and construction
    if not (run / "eval_items.json").exists():
        write_evals(run, df[["question_index", "is_correct"]].reset_index(drop=True), p["n_eval_cell"])
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    if not (run / "paradigm_hiddens.pt").exists():
        rows, H = paradigm_unsteered(model, items, list(df.index), df, p["cap"], p["fifth_layers"], keep)
        for kind, extra in (("commit", lambda r: dict(stored_logprob_A=r.logprob_A, stored_logprob_B=r.logprob_B,
                                                      stored_logit_B=r.logprob_B - r.logprob_A)),
                            ("conf", lambda r: dict(stored_confidence_class=r.confidence_class,
                                                    stored_confidence_midpoint=r.confidence_midpoint))):
            out = pd.DataFrame(rows[kind])
            info = pd.DataFrame([dict(eval=int(q in set(evals)), gt_position=int(df.loc[q].gt_position),
                                      p1_answer=int(float(df.loc[q].p1_answer)), **extra(df.loc[q]))
                                 for q in out.question_index])
            save_csv(run / f"paradigm_unsteered_{kind}.csv", pd.concat([out, info], axis=1))
        torch.save(dict(H, question_index=list(df.index), layers=p["cap"], fifth_layers=p["fifth_layers"]),
                   run / "paradigm_hiddens.pt")
    if not (run / "vectors.pt").exists():
        build_paradigm(run, cfg["transfer"], p["n_group"], p["max_choice"])
    vecs = torch.load(run / "vectors.pt")

    if not (run / "paradigm_swap.csv").exists():
        rng, rows = np.random.default_rng(0), []
        ans = df.loc[evals].p1_answer.astype(float).astype(int)
        for d in (1, 2, 3, 4):
            g = rng.permutation(sorted(ans.index[ans == d]))
            for i, q in enumerate(g):
                donor = int(g[(i + 1) % len(g)])  # cyclic shift of a shuffled group: nobody keeps their own trace
                pos = paradigm_item(tok, df.loc[q], think, df.loc[donor].trace)["commit"]
                with torch.no_grad():
                    lp = model(input_ids=pos["ids"][None].to(model.device), use_cache=False,
                               logits_to_keep=1).logits[0, -1].float().log_softmax(-1)[keep["commit"]].cpu()
                rows.append(dict(question_index=int(q), donor=donor, own_trace=int(donor == q), **commit_readout(lp),
                                 **paradigm_meta(df, q, pos), donor_truncated=int(df.loc[donor].p1_truncated)))
        save_csv(run / "paradigm_swap.csv", rows)
        print(f"trace swap: {len(rows)} items, {sum(r['own_trace'] for r in rows)} alone in their answer group",
              flush=True)

    sh_i, sh_n = map(int, cfg["shard"].split("/")) if cfg.get("shard") else (0, 1)
    timing = run / (f"paradigm_timing_shard{sh_i}of{sh_n}.json" if sh_n > 1 else "paradigm_timing.json")
    out_dir = run / "paradigm"

    # ---- Step 1: decision position, prefix cached up to it
    if "1" in steps:
        conds = step1_conds(p)
        for k in range(0, len(evals), p["chunk"]):
            path = out_dir / f"step1_{k // p['chunk']:03d}.csv"
            if path.exists():
                continue
            t0, rows = time.time(), []
            for q in evals[k:k + p["chunk"]]:
                pos = items[q]["commit"]
                lps, ns = steer_item(model, pos, conds, vecs, keep["commit"], cfg["kv_gb"], cfg["max_rows"])
                rows += [paradigm_row(q, "step1", c, lp, n, "commit", paradigm_meta(df, q, pos))
                         for c, lp, n in zip(conds, lps, ns)]
            save_csv(path, rows)
            append_timing(timing, dict(condition=path.stem, conditions=len(conds), items=len(rows) // len(conds),
                                       minutes=round((time.time() - t0) / 60, 2)))
            print(f"  step1 items {k + 1}-{k + len(rows) // len(conds)}/{len(evals)}: {time.time() - t0:.0f}s",
                  flush=True)

    # ---- Steps 2 and 3: trace positions, prefix cached up to the trace start
    all23 = step23_conds(p)
    todo = [c for i, c in enumerate(all23) if i % sh_n == sh_i and c["step"][-1] in steps
            and not (out_dir / f"{cond_name(c)}.csv").exists()]
    if cfg.get("limit"):
        todo = todo[:cfg["limit"]]
    for z in [c for c in all23 if c["vector"] == NONE][::-1]:  # every run touching a step writes its missing alpha 0
        if z not in todo and any(c["step"] == z["step"] for c in todo) and not (out_dir / f"{cond_name(z)}.csv").exists():
            todo.insert(0, z)
    for step, kind in (("step2", "commit"), ("step3", "conf")):
        cs = [c for c in todo if c["step"] == step]
        for g0 in range(0, len(cs), cfg["max_rows"]):
            group, t0, skipped = cs[g0:g0 + cfg["max_rows"]], time.time(), 0
            rows = {cond_name(c): [] for c in group}
            for q in evals:
                pos = items[q][kind]
                if pos["t0"] == pos["t1"]:
                    skipped += 1
                    continue
                lps, ns = steer_item(model, pos, group, vecs, keep[kind], cfg["kv_gb"], cfg["max_rows"])
                for c, lp, n in zip(group, lps, ns):
                    rows[cond_name(c)].append(paradigm_row(q, step, c, lp, n, kind, paradigm_meta(df, q, pos)))
            for name, rs in rows.items():
                save_csv(out_dir / f"{name}.csv", rs)
            dt = (time.time() - t0) / 60
            for name in rows:
                append_timing(timing, dict(condition=name, group_size=len(group), items=len(evals) - skipped,
                                           skipped_empty_trace=skipped, minutes=round(dt / len(group), 2)))
            print(f"  {step}: {len(group)} conditions over {len(evals) - skipped} items ({skipped} empty traces "
                  f"skipped) in {dt:.1f} min, {dt / len(group):.2f} min per condition", flush=True)


# ---- readouts of all three calls under the same steering (specs/PARADIGM-READOUTS-SPEC.md) ----------------------

READOUT_CALLS = ("commit", "answer", "verbal")


def answer_items(tok, harness, qs, thinking):
    """Answer call: the harness run's Phase 1 text up to the end of think, built as the decision stage builds it, for
    the items of qs with a complete trace -> {q: (positions as paradigm_positions, chosen digit = final_answer)}."""
    h = harness_phases(harness, tok, thinking)
    h1 = h[h.phase == 1].set_index("question_index")
    out = {}
    for q in qs:
        r = h1.loc[q]
        if r.truncated:
            continue
        rendered = render(tok, r.prompt, thinking, False)
        ids, _, _, ans = trace_positions(tok, rendered, r)
        assert ans is not None, q
        pos = paradigm_positions(tok, rendered, probe_text(rendered, r.reasoning), False)
        assert ids[:ans + 1] == pos["ids"].tolist(), f"{q}: decision-stage ids differ from probe_text ids"
        assert pos["t0"] == len(tok(rendered).input_ids) and pos["t1"] == ans == pos["dec"], q
        assert 1 <= int(r.final_answer) <= 4, q
        out[q] = (pos, int(r.final_answer))
    return out


def answer_readout(lp4, chosen, tau):
    """lp4: log P of digits 1-4 (max over variants, as digit_lps); tau: the harness run's Phase 0 fit, for P_cal."""
    import torch
    lp4, c = torch.as_tensor(lp4).float(), chosen - 1
    others = torch.cat([lp4[:c], lp4[c + 1:]])
    return {**{f"lp_{d + 1}": float(lp4[d]) for d in range(4)}, "M": float(lp4[c] - others.logsumexp(0)),
            "P_cal": float((lp4 / tau).softmax(0)[c]), "top_digit": int(lp4.argmax()) + 1,
            "digit_mass": float(lp4.exp().sum())}


def verbal_readout(lp):
    """conf_readout plus H = log P(classes from 0.5 up) - log P(classes below), over the ten class first tokens."""
    import torch
    from prompts import CONFIDENCE_CLASSES
    lp = torch.as_tensor(lp).float()
    hi = torch.tensor([lo >= 0.5 for lo, _ in CONFIDENCE_CLASSES.values()])
    return {**conf_readout(lp), "H": float(lp[hi].logsumexp(0) - lp[~hi].logsumexp(0))}


def call_readout(call, lp, chosen, tau=None):
    if call == "commit":
        r = commit_readout(lp)
        return {**r, "D": r["lp_A"] - r["lp_B"]}
    return verbal_readout(lp) if call == "verbal" else answer_readout(lp, chosen, tau)


def readouts_conds(p, call, run):
    """Conditions of a call in Run A / B, by position mode; each mode is one prefill + feed path with its alpha 0
    (vector NONE) first."""
    cond = lambda v, L, a, mode: dict(vector=v, layer=L, alpha=a, mode=mode, fifth=-1)
    L = p["step2_layer"]
    if run == "B":
        return {"trace": [cond(NONE, -1, 0, "trace")] + [cond("V_transfer", L, a, "trace") for a in STEP2_ALPHAS]}
    out = {"end": [cond(NONE, -1, 0, "end")]
           + [cond("V_transfer", l, a, "end") for l in p["step1_layers"] for a in STEP1_ALPHAS]
           + [cond(f"random_{s}", L, a, "end") for s in range(3) for a in (-4, 4)]}
    if call == "verbal":
        out["end"] += [cond("V_conf", L, a, "end") for a in (-4, 4)]
        out["readout"] = [cond(NONE, -1, 0, "readout")] + [cond(v, L, a, "readout") for v in ("V_transfer", "V_conf")
                                                           for a in (-4, 4)]
    return out


def run_readouts(model, tok, run, cfg, p, df, items, keep):
    """specs/PARADIGM-READOUTS-SPEC.md (paradigm --plan readouts): vectors.pt and eval_items.json of
    cfg["vectors_run_dir"] (read only; nothing built). Steps "A" (one-token positions, prefix cached) and / or "B"
    (trace positions) -> readouts/run<A|B>_<call>_<chunk>.csv; every readout in full precision (fp32_logprobs) plus
    the standard one (columns suffixed _std). Commit and verbal calls: the eval items; answer call: those with a
    complete harness trace. P_cal uses the tau in the harness run's analysis.json (analyze.py)."""
    import torch
    src_run = Path(cfg["vectors_run_dir"])
    assert run.resolve() != src_run.resolve(), f"refusing to write into the vectors run {src_run}"
    steps = set(str(cfg["steps"]).split(","))
    assert steps <= {"A", "B"}, f"--plan readouts takes --steps A, B or A,B, not {cfg['steps']}"
    ev_text = (src_run / "eval_items.json").read_text()
    if (run / "eval_items.json").exists():
        assert json.loads((run / "eval_items.json").read_text()) == json.loads(ev_text), "eval items differ"
    else:
        (run / "eval_items.json").write_text(ev_text)
    evals = json.loads(ev_text)["question_index"]
    vecs = torch.load(src_run / "vectors.pt")
    ans = answer_items(tok, cfg["harness"], evals, cfg["thinking"])
    assert all(c == int(float(df.loc[q].p1_answer)) for q, (_, c) in ans.items()), "harness answers differ from source"
    tau = json.loads((Path(cfg["harness"]) / "analysis.json").read_text())["tau"]
    print(f"{len(evals)} eval items, {len(ans)} with a complete trace (answer call); tau {tau}", flush=True)
    digits = digit_token_ids(tok)[:4]
    spans = [sum(map(len, digits[:d])) for d in range(5)]
    keep_of = {"commit": keep["commit"], "answer": sum(digits, []), "verbal": keep["conf"]}
    lp_of = lambda call, x: torch.stack([x[a:b].max() for a, b in zip(spans, spans[1:])]) if call == "answer" else x
    pos_of = lambda call, q: ans[q][0] if call == "answer" else items[q]["commit" if call == "commit" else "conf"]
    qs_of = {"commit": evals, "answer": [q for q in evals if q in ans], "verbal": evals}
    sh_i, sh_n = map(int, cfg["shard"].split("/")) if cfg.get("shard") else (0, 1)
    timing = run / (f"readouts_timing_steps{''.join(sorted(steps))}"
                    + (f"_shard{sh_i}of{sh_n}" if sh_n > 1 else "") + ".json")
    for name in sorted(steps):
        for call in READOUT_CALLS:
            groups, qs = readouts_conds(p, call, name), qs_of[call]
            n_cond = sum(map(len, groups.values()))
            for k in range(0, len(qs), p["chunk"]):
                path = run / "readouts" / f"run{name}_{call}_{k // p['chunk']:03d}.csv"
                if (k // p["chunk"]) % sh_n != sh_i or path.exists():
                    continue
                t0, rows = time.time(), []
                for q in qs[k:k + p["chunk"]]:
                    pos = pos_of(call, q)
                    assert name == "A" or pos["t0"] < pos["t1"], f"{q}: empty trace"
                    meta, chosen = paradigm_meta(df, q, pos), ans[q][1] if call == "answer" else None
                    for conds in groups.values():
                        lps, std, ns = steer_item(model, pos, conds, vecs, keep_of[call], cfg["kv_gb"],
                                                  cfg["max_rows"], fp32=True)
                        for c, lp, s, n in zip(conds, lps, std, ns):
                            ro, rs = (call_readout(call, lp_of(call, x), chosen, tau) for x in (lp, s))
                            rows.append(dict(question_index=q, call=call, vector=c["vector"], layer=c["layer"],
                                             alpha=c["alpha"], mode=c["mode"], n_steered=n, **meta,
                                             **({"chosen": chosen} if call == "answer" else {}), **ro,
                                             **{f"{key}_std": v for key, v in rs.items()}))
                save_csv(path, rows)
                append_timing(timing, dict(condition=path.stem, conditions=n_cond, items=len(rows) // n_cond,
                                           minutes=round((time.time() - t0) / 60, 2)))
                print(f"  run {name} {call} items {k + 1}-{k + len(rows) // n_cond}/{len(qs)}: {n_cond} conditions, "
                      f"{time.time() - t0:.0f}s", flush=True)


# ---- Modal ---------------------------------------------------------------------------------

STAGES = {"notrace": run_notrace, "gate": run_gate, "reason": run_reason, "pretrace": run_pretrace,
          "trace_diag": run_trace_diag, "decision": run_decision, "paradigm": run_paradigm}


def run_name(model, tag, revision=""):
    """steer-<model>[_<revision>]-<tag>: one folder per checkpoint and tag."""
    return f"steer-{model.split('/')[-1]}{'_' + revision if revision else ''}-{tag}"


def run_dir(cfg):
    return Path("/results") / run_name(cfg["model"], cfg["tag"], cfg.get("revision", ""))


def transfer_path(transfer_run):
    return f"/results/{transfer_run}/vectors.pt" if transfer_run else TRANSFER_FILE


@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], timeout=8 * 60 * 60,
              memory=65536, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def stage(cfg: dict) -> str:
    import torch
    import transformers
    model, tok = load_model(cfg["model"], revision=cfg.get("revision") or None)
    cache.commit()
    run = run_dir(cfg)
    run.mkdir(parents=True, exist_ok=True)
    if cfg["stage"] in DEFAULT_LAYERS and not cfg.get("layers"):
        cfg["layers"] = DEFAULT_LAYERS[cfg["stage"]](len(decoder_layers(model)))
    t0 = time.time()
    STAGES[cfg["stage"]](model, tok, run, cfg)
    name = cfg["stage"] if cfg["stage"] != "reason" else f"reason_L{cfg['layer']}_{cfg['vector']}_T{cfg['temperature']:g}"
    if cfg["stage"] == "paradigm":  # one params file per steps / shard combination
        name = f"{cfg.get('plan') or 'paradigm'}_steps{cfg['steps'].replace(',', '')}" + (
            f"_shard{cfg['shard'].replace('/', 'of')}" if cfg.get("shard") else "")
    (run / f"{name}_params.json").write_text(json.dumps(
        {**cfg, "minutes": round((time.time() - t0) / 60, 1), "torch": torch.__version__,
         "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name()}, indent=2))
    results.commit()
    return f"{cfg['stage']} done -> {RESULTS_VOLUME}/{run.name}"


def spawn(gpu, **cfg):
    # spawn, don't wait: a client blocked on .remote() cancels the run if it crashes (see abstention_modal.main)
    call = stage.with_options(gpu=gpu).spawn(cfg)
    print(f"spawned {cfg['stage']} {run_name(cfg['model'], cfg['tag'], cfg.get('revision', ''))}: {call.object_id}")


def ints(s):
    """"16,20,24" -> [16, 20, 24]; "" -> []."""
    return [int(x) for x in s.split(",")] if s else []


@app.local_entrypoint()
def notrace(model: str, thinking: str, tag: str = "main", n: int = 1000, gpu: str = "H200", batch: int = 32,
            questions: str = "popqa", answer_prefix: str = "", chat_template_from: str = ""):
    assert not answer_prefix or thinking == "native", "--answer-prefix follows the force-closed think block"
    spawn(gpu, stage="notrace", model=model, thinking=thinking, tag=tag, n=n, batch=batch, questions=questions,
          answer_prefix=answer_prefix, chat_template_from=chat_template_from)


@app.local_entrypoint()
def gate(model: str, thinking: str, tag: str = "main", gpu: str = "H200", batch: int = 32, questions: str = "popqa",
         answer_prefix: str = "", chat_template_from: str = "", plan: str = "", layers: str = "", alphas: str = ""):
    """--plan stages: STEERING-STAGES-SPEC.md Step 1 sub-steps 2-4 (--layers: L* candidates, default stages_layers);
    --alphas overrides the real vector's doses (default: -2..2, or -8..8 with --plan stages)."""
    assert not answer_prefix or thinking == "native", "--answer-prefix follows the force-closed think block"
    assert plan in ("", "stages"), "--plan stages or nothing"
    spawn(gpu, stage="gate", model=model, thinking=thinking, tag=tag, batch=batch, questions=questions,
          answer_prefix=answer_prefix, chat_template_from=chat_template_from, plan=plan, layers=ints(layers),
          alphas=ints(alphas))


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
    spawn(gpu, stage="reason", model=model, thinking=thinking, tag=tag, layer=layer, alphas=ints(alphas),
          positions=positions.split(","), vector=vector, temperature=temperature, seed=seed, n=n, budget=budget,
          batch=batch, questions=questions)


@app.local_entrypoint()
def trace_diag(model: str, thinking: str, tag: str = "main", condition: str = "unsteered_T0.6", layers: str = "",
               gpu: str = "H200"):
    """--layers default: trace_diag_layers of the model's depth."""
    spawn(gpu, stage="trace_diag", model=model, thinking=thinking, tag=tag, condition=condition, layers=ints(layers))


@app.local_entrypoint()
def decision(model: str, harness_tag: str, thinking: str = "native", tag: str = "decision",
             transfer_run: str = "", pre_run: str = "", layers: str = "",
             alphas: str = ",".join(map(str, DECISION_ALPHAS)), gpu: str = "H200",
             n_eval_cell: int = 150, chunk: int = 20, kv_gb: float = 40.0, max_rows: int = 256):
    """--pre-run: pre-trace run whose `real` is V_pre and whose eval_items.json is reused. --layers default:
    sweep_layers of the model's depth. --kv-gb: memory for the per-row prefix cache copies (32B bf16 weights take
    ~64 GB of the H200's 141)."""
    assert thinking in ("native", "on"), "the decision point follows a reasoning trace"
    spawn(gpu, stage="decision", model=model, thinking=thinking, tag=tag, harness_tag=harness_tag,
          harness=f"/results/{harness_tag}", transfer_run=transfer_run, transfer=transfer_path(transfer_run),
          pre_run=f"/results/{pre_run}" if pre_run else "",
          pre_vectors=f"/results/{pre_run}/vectors.pt" if pre_run else "",
          layers=ints(layers), alphas=ints(alphas), n_eval_cell=n_eval_cell, chunk=chunk, kv_gb=kv_gb,
          max_rows=max_rows)


@app.local_entrypoint()
def paradigm(model: str, source_tag: str, tag: str = "paradigm", steps: str = "1", revision: str = "",
             transfer_run: str = "", gpu: str = "H200", limit: int = 0, shard: str = "", kv_gb: float = 40.0,
             max_rows: int = 64, plan: str = "", vectors_run: str = "", harness_tag: str = ""):
    """specs/PARADIGM-STEERING-SPEC.md on the stored texts of the commit_abstain run --source-tag (layout a), rendered
    with its thinking mode. --revision: HF branch of an intermediate checkpoint (the source run's). --steps: any of
    1, 2, 3, or 0 for Step 0 alone (Step 0 runs whenever its outputs are missing; Step 4 is analysis only,
    analyze_steering.py --paradigm). --transfer-run: a volume run whose vectors.pt replaces the shipped V_transfer.
    --limit N: only the first N not-yet-done Step 2/3 conditions (timing). --shard i/n: Step 2/3 conditions with
    index mod n == i. --kv-gb: memory for the per-row caches and activations; --max-rows: conditions per item pass
    (Steps 2/3: also conditions grouped per sweep over the items).
    --plan readouts: specs/PARADIGM-READOUTS-SPEC.md, --steps A and / or B, vectors and eval items of --vectors-run
    (default steer-<model>[_<revision>]-paradigm), answer call from --harness-tag; --shard i/n then takes item chunks
    mod n."""
    assert not shard or len(shard.split("/")) == 2, "--shard i/n"
    assert plan in ("", "readouts"), "--plan readouts or nothing"
    if plan == "readouts":
        vectors_run = vectors_run or run_name(model, "paradigm", revision)
        assert run_name(model, tag, revision) != vectors_run, "--tag would write into the vectors run"
        assert set(steps.split(",")) <= {"A", "B"}, "--plan readouts takes --steps A, B or A,B"
        assert harness_tag, "--plan readouts needs --harness-tag (the harness run the source took its Phase 1 from)"
    spawn(gpu, stage="paradigm", model=model, tag=tag, source_tag=source_tag,
          source=f"/results/{source_tag}", steps=steps, transfer_run=transfer_run, revision=revision,
          transfer=transfer_path(transfer_run), limit=limit, shard=shard, kv_gb=kv_gb, max_rows=max_rows,
          **(dict(plan=plan, vectors_run=vectors_run, vectors_run_dir=f"/results/{vectors_run}",
                  harness_tag=harness_tag, harness=f"/results/{harness_tag}") if plan else {}))
