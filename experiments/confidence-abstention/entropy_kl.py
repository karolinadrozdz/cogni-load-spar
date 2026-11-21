"""ENTROPY-SPEC.md Experiment B: next-token distributions of two checkpoints at matched contexts.

    modal run --detach entropy_kl.py::main --pair dpo-rl750     # pairs: sft-dpo, dpo-rl750, rl750-rl2300, dpo-rl2300
    python entropy_kl.py summarize                               # results/entropy-kl/<pair>.csv.gz -> summary CSVs

Checkpoints and pairs: runs.KL_CHECKPOINTS / KL_PAIRS. For each of the 300 steering eval items and each source (the earlier and the later checkpoint's own Phase 2
trace from its harness run), one teacher-forced forward pass per model over prompt + continuation. At every position
that predicts a generated token: entropies, KL(later || earlier / T) for T in TEMPS, top-1 agreement, and the slope
and R^2 of later on earlier logits over the earlier model's top 50. Output: /results/entropy-kl/<pair>.csv.gz
(csv, not parquet: the steering image ends in add_local layers, so pyarrow cannot be installed on top of it).
system_prompt: version of the template default system prompt the trace was rendered with (runs.SYSTEM_PROMPTS).
pos_tag: q1..q5 = fifth of the trace (tokens through the one completing "</think>"), answer = first content token,
post = the rest ("\\n\\n" after </think>, content tokens after the first).
"""

import time
from pathlib import Path

import modal

from prompts import SYSTEM_OPEN, system_prompt
from runs import KL_CHECKPOINTS, KL_PAIRS, STEER_EVAL_RUN, SYSTEM_PROMPTS, THINK, think_tag
from steering_modal import (HERE, cache, harness_phases, hf_secret, image, load_model, render, results,
                            trace_positions)

CHECKPOINTS = {c: (THINK[label][1], think_tag(label)) for c, label in KL_CHECKPOINTS.items()}  # -> (model, harness tag)
PAIRS = KL_PAIRS
EVAL_ITEMS = f"{STEER_EVAL_RUN}/eval_items.json"
THINKING = "native"  # the Think checkpoints' --thinking mode
TEMPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)
CHUNK = 1024  # positions per logit block: 1024 x ~100k float32 = ~0.4 GB per model

app = modal.App("entropy-kl", image=image.add_local_python_source("steering_modal"))


def tokenizer_fingerprint(tok):
    """Everything but the chat template, which differs in its default system prompt (each trace keeps its own)."""
    return (tok.get_vocab(), tok.special_tokens_map,
            {i: str(t) for i, t in tok.added_tokens_decoder.items()}, tok.backend_tokenizer.to_str())


def assert_same_tokenizers(names):
    from transformers import AutoTokenizer
    toks = [AutoTokenizer.from_pretrained(n) for n in names]
    ref = tokenizer_fingerprint(toks[0])
    for n, t in zip(names[1:], toks[1:]):
        assert tokenizer_fingerprint(t) == ref, f"tokenizer of {n} differs from {names[0]}"
    print(f"tokenizers identical: {', '.join(names)}", flush=True)


def position_stats(z_e, z_l, temps=TEMPS, k=50):
    """Per row of float32 logits [n, V] (earlier z_e, later z_l): dict of [n] tensors (kl: [n, len(temps)])."""
    import torch
    lp_e, lp_l = z_e.log_softmax(-1), z_l.log_softmax(-1)
    p_l = lp_l.exp()
    neg_h_l = (p_l * lp_l).sum(-1)
    kl = torch.stack([neg_h_l - (p_l * (z_e / T).log_softmax(-1)).sum(-1) for T in temps], 1)
    top = z_e.topk(k, -1).indices  # highest earlier-model probability = highest z_e
    x, y = z_e.gather(-1, top), z_l.gather(-1, top)
    x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    sxy, sxx, syy = (x * y).sum(-1), (x * x).sum(-1), (y * y).sum(-1)
    return dict(H_e=-(lp_e.exp() * lp_e).sum(-1), H_l=-neg_h_l, kl=kl,
                top1_agree=(z_e.argmax(-1) == z_l.argmax(-1)).float(), slope=sxy / sxx, r2=sxy ** 2 / (sxx * syy))


def pos_tags(n_gen, k, j):
    """Tag of generated token t (predicted by position prompt_end + t): trace fifth for t < k, answer at j."""
    return [f"q{5 * t // k + 1}" if t < k else "answer" if t == j else "post" for t in range(n_gen)]


def final_hidden(model, ids):
    import torch
    with torch.no_grad():
        return model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[0]


def sequence_stats(model_e, model_l, ids, start, chunk=CHUNK):
    """position_stats at positions start .. len(ids) - 2 (each predicts the next token), logits never stored."""
    import numpy as np
    import torch
    h_e, h_l = final_hidden(model_e, ids), final_hidden(model_l, ids)
    out = []
    with torch.no_grad():
        for a in range(start, len(ids) - 1, chunk):
            b = min(a + chunk, len(ids) - 1)
            z_e = model_e.lm_head(h_e[a:b]).float()
            z_l = model_l.lm_head(h_l[a:b]).float().to(z_e.device)
            out.append({key: v.cpu().numpy() for key, v in position_stats(z_e, z_l).items()})
    return {key: np.concatenate([o[key] for o in out]) for key in out[0]}


def template_version(text):
    """runs.SYSTEM_PROMPTS name of the system prompt a rendered trace carries; "none" without one."""
    return SYSTEM_PROMPTS[system_prompt(text)] if SYSTEM_OPEN in text else "none"


def load_traces(results_root, tag, items, n, tok, check_render=True):
    """Phase 2 rows of the eval items (first n by question_index); checks tok renders prompts as the harness run did."""
    df = harness_phases(results_root / tag, tok, THINKING, check_render)
    df = df[(df.phase == 2) & df.question_index.isin(items)]
    assert len(df) == len(items), f"{tag}: {len(df)} of {len(items)} eval items in Phase 2"
    return df.sort_values("question_index").head(n)


def run_pair(model_e, model_l, toks, results_root, pair, n, check_render=True):
    """toks: source -> its tokenizer; each trace is rendered with the template of the model that generated it."""
    import json
    import pandas as pd
    assert model_e.lm_head.out_features == model_l.lm_head.out_features, "logit widths differ"
    items = json.loads((results_root / EVAL_ITEMS).read_text())["question_index"]
    frames, t0 = [], time.time()
    for source in pair.split("-"):
        tok = toks[source]
        df = load_traces(results_root, CHECKPOINTS[source][1], items, n, tok, check_render)
        for m, r in enumerate(df.itertuples()):
            text = render(tok, r.prompt, THINKING, False)
            ids, pe, trace, ans = trace_positions(tok, text, r)
            s = sequence_stats(model_e, model_l, ids, pe)
            n_gen = len(ids) - 1 - pe
            frames.append(pd.DataFrame(dict(
                item=r.question_index, source=source, system_prompt=template_version(text),
                pos_tag=pos_tags(n_gen, len(trace) + 1, None if ans is None else ans - pe),
                H_e=s["H_e"], H_l=s["H_l"], **{f"kl_T{T}": s["kl"][:, i] for i, T in enumerate(TEMPS)},
                top1_agree=s["top1_agree"], slope=s["slope"], r2=s["r2"])))
            if m % 50 == 0:
                print(f"  {source} trace {m + 1}/{len(df)}: {len(ids)} tokens, {time.time() - t0:.0f}s", flush=True)
    return pd.concat(frames, ignore_index=True)


@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], timeout=8 * 60 * 60,
              memory=65536)
def pair_stage(pair: str, n: int) -> str:
    earlier, later = (CHECKPOINTS[c][0] for c in pair.split("-"))
    assert_same_tokenizers([m for m, _ in CHECKPOINTS.values()])
    model_e, tok_e = load_model(earlier, "cuda:0")
    model_l, tok_l = load_model(later, "cuda:1")
    cache.commit()
    t0 = time.time()
    df = run_pair(model_e, model_l, dict(zip(pair.split("-"), (tok_e, tok_l))), Path("/results"), pair, n)
    out = Path("/results/entropy-kl") / f"{pair}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    results.commit()
    return f"{pair}: {len(df)} positions in {(time.time() - t0) / 60:.1f} min -> {out}"


@app.local_entrypoint()
def main(pair: str, n: int = 300, gpu: str = "H200:2", local_model: str = ""):
    assert pair in PAIRS, f"--pair one of {PAIRS}"
    if local_model:
        # CPU check: local_model plays both checkpoints on local results/
        model, tok = load_model(local_model, "cpu")
        df = run_pair(model, model, {c: tok for c in pair.split("-")}, HERE / "results", pair, n, check_render=False)
        print(df.groupby(["source", "pos_tag"]).size(), df.describe().T, sep="\n")
        return
    # spawn, don't wait: a client blocked on .remote() cancels the run if it crashes (see abstention_modal.main)
    call = pair_stage.with_options(gpu=gpu).spawn(pair, n)
    print(f"spawned entropy-kl {pair}: {call.object_id}")


# ---- local summary: python entropy_kl.py summarize  (reads results/entropy-kl/<pair>.csv.gz) -------------------

def summary_row(g):
    import numpy as np
    kl = np.array([g[f"kl_T{T}"].mean() for T in TEMPS])
    best = int(kl.argmin())
    return dict(n_positions=len(g), H_earlier=g.H_e.mean(), H_later=g.H_l.mean(), later_lower_H=(g.H_l < g.H_e).mean(),
                kl_T1=kl[0], T_star=TEMPS[best], kl_T_star=kl[best], kl_removed=1 - kl[best] / kl[0],
                top1_agree=g.top1_agree.mean(), median_slope=g.slope.median(), median_r2=g.r2.median())


def summarize(root=HERE / "results" / "entropy-kl"):
    import pandas as pd
    rows, split = [], []
    for pair in PAIRS:
        if not (root / f"{pair}.csv.gz").exists():
            print(f"{pair}: no output, skipped")
            continue
        df = pd.read_csv(root / f"{pair}.csv.gz", dtype={"system_prompt": str, "source": str, "pos_tag": str})
        for source, g in df.groupby("source", sort=False):
            rows.append(dict(pair=pair, source=source, system_prompt="/".join(sorted(g.system_prompt.unique())),
                             **summary_row(g)))
            if pair == "dpo-rl2300":
                for tag in ["q1", "q2", "q3", "q4", "q5", "answer"]:
                    split.append(dict(pair=pair, source=source, pos_tag=tag, **summary_row(g[g.pos_tag == tag])))
    for name, t in (("entropy_kl_summary", rows), ("entropy_kl_by_position", split)):
        t = pd.DataFrame(t)
        t.to_csv(root / f"{name}.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 4):
            print(t.to_string(index=False), "\n")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["summarize"]:
        summarize()
