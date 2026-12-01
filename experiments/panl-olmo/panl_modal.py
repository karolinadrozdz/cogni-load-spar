"""GPU jobs for the PANL experiment (PROJECT_BRIEF §5), on Modal.

    modal run panl_modal.py::pilot --config configs/minimal.yaml    # step 1: tokenization pilot

Run from experiments/panl-olmo. Outputs go to the `panl-olmo` volume under <run>/ and the
local entrypoints also copy small results into results/<run>/.
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "transformers==4.57.6", "accelerate==1.10.1", "safetensors",
                    "numpy==2.2.6", "pandas==2.3.3", "pyarrow==21.0.0", "pyyaml==6.0.2",
                    "huggingface_hub[hf_transfer]==0.36.2")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("panl")
)
app = modal.App("panl-olmo", image=image)
cache = modal.Volume.from_name("panl-hf-cache", create_if_missing=True)
vol = modal.Volume.from_name("panl-olmo", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")
GPU = "H100"


def _load(cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"]),
        device_map="cuda").eval()
    cache.commit()
    return tok, model


def _render(tok, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True)


def _generate(tok, model, texts, max_new, stop_ids, batch=32):
    """Greedy, left-padded batches; a sequence stops at its first token in `stop_ids`.
    Returns the generated ids per item, up to and including the stop token."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    stop = torch.tensor(sorted(stop_ids), device="cuda")

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return torch.isin(input_ids[:, -1], stop)

    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                               top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
                               eos_token_id=sorted(stop_ids),
                               stopping_criteria=StoppingCriteriaList([Stop()]))
        for row in g[:, enc.input_ids.shape[1]:].tolist():
            ids = []
            for t in row:
                ids.append(t)
                if t in stop_ids:
                    break
            out.append(ids)
    return out


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=3600)
def pilot_fn(cfg: dict, items: list[dict]) -> dict:
    """Step 1: free generation (to see what the model writes) and the answer-then-teacher-force
    procedure on `items`, with token sequences, PANL checks and the CC label distribution."""
    import torch
    from panl.common import LETTERS, MIDPOINTS, answer_text, find_positions, grade, make_prompt

    tok, model = _load(cfg)
    vocab = len(tok)
    dec = [tok.decode([i]) for i in range(vocab)]
    nl_ids = {i for i, s in enumerate(dec) if "\n" in s}
    eos_ids = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    spaced = [tok.convert_tokens_to_ids("Ġ" + c) for c in LETTERS]
    bare = [tok.convert_tokens_to_ids(c) for c in LETTERS]
    conf_ids = tok.encode("Confidence:", add_special_tokens=False)

    texts = [_render(tok, make_prompt(cfg["prompt"], it["question"])) for it in items]
    free = _generate(tok, model, texts, 48, eos_ids)
    ans = _generate(tok, model, texts, cfg["max_answer_tokens"], nl_ids | eos_ids)

    rows = []
    for it, text, f_ids, a_ids in zip(items, texts, free, ans):
        p_ids = tok.encode(text, add_special_tokens=False)
        a_tok = [dec[i] for i in a_ids]
        pos = find_positions(a_tok, len(p_ids))
        full = p_ids + a_ids + conf_ids
        retok = tok.encode(text + tok.decode(a_ids) + "Confidence:", add_special_tokens=False)
        row = {"item": it["item"], "question": it["question"], "free": tok.decode(f_ids),
               "free_tokens": [dec[i] for i in f_ids], "answer_tokens": a_tok,
               "answer": answer_text(tok.decode(a_ids)),
               "correct": grade(answer_text(tok.decode(a_ids)), it["aliases"]),
               "retok_consistent": retok == full, **pos}
        with torch.no_grad():
            lg = model(torch.tensor([full], device="cuda")).logits[0, -1].float()
        pr = lg.softmax(-1)
        ps, pb = pr[spaced], pr[bare]
        row.update({"mass_spaced": ps.sum().item(), "mass_bare": pb.sum().item(),
                    "top_tokens": [(dec[i], round(v, 4)) for v, i in
                                   zip(*[x.tolist() for x in pr.topk(5)])],
                    "conf_class": int(ps.argmax()),
                    "expected_conf": float((ps / ps.sum() * torch.tensor(MIDPOINTS,
                                            device="cuda")).sum())})
        if pos["ok"]:
            row["tokens_around"] = [tok.decode([t]) for t in full[pos["AC"] - 1:pos["CC"] + 1]]
        rows.append(row)
    summary = {
        "n": len(rows), "panl_ok": sum(r["ok"] for r in rows),
        "reasons": {r["reason"]: sum(x["reason"] == r["reason"] for x in rows) for r in rows},
        "retok_consistent": sum(r["retok_consistent"] for r in rows),
        "free_format_ok": sum(r["free"].startswith("Answer:") and "\nConfidence: " in r["free"]
                              for r in rows),
        "mean_mass_spaced": sum(r["mass_spaced"] for r in rows) / len(rows),
        "mean_mass_bare": sum(r["mass_bare"] for r in rows) / len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "n_layers": model.config.num_hidden_layers, "d_model": model.config.hidden_size,
        "rendered_example": texts[0],
    }
    out = Path("/vol") / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    vol.commit()
    return {"summary": summary, "rows": rows}


def _masked_generate(tok, model, texts, max_new, banned, stop_ids, batch=32):
    """Greedy answer decoding with every id in `banned` masked out (merged-newline tokens).

    Returns, per item, (generated ids up to and including the stop token, first step at which the
    *unmasked* argmax was a banned token or None, that token id or None). Because decoding is
    greedy, the masked and unmasked runs agree on every token before that step, so the flag says
    exactly whether the unconstrained model would have merged its newline (or emitted another
    banned token first)."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, \
        StoppingCriteriaList

    ban = torch.tensor(sorted(banned), device="cuda")
    stop = torch.tensor(sorted(stop_ids), device="cuda")

    class Mask(LogitsProcessor):
        def __init__(self, n, n_prompt):
            self.flag_step = [None] * n
            self.flag_tok = [None] * n
            self.n_prompt = n_prompt

        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - self.n_prompt
            done = (torch.isin(input_ids[:, self.n_prompt:], stop).any(1) if step > 0
                    else torch.zeros(len(input_ids), dtype=torch.bool, device="cuda"))
            top = scores.argmax(-1)
            hit = torch.isin(top, ban) & ~done
            for r in hit.nonzero().flatten().tolist():
                if self.flag_step[r] is None:
                    self.flag_step[r], self.flag_tok[r] = step, int(top[r])
            scores[:, ban] = float("-inf")
            return scores

    class Stop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return torch.isin(input_ids[:, -1], stop)

    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        mask = Mask(len(enc.input_ids), enc.input_ids.shape[1])
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                               top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
                               eos_token_id=sorted(stop_ids),
                               logits_processor=LogitsProcessorList([mask]),
                               stopping_criteria=StoppingCriteriaList([Stop()]))
        for r, row in enumerate(g[:, enc.input_ids.shape[1]:].tolist()):
            ids = []
            for t in row:
                ids.append(t)
                if t in stop_ids:
                    break
            out.append((ids, mask.flag_step[r], mask.flag_tok[r]))
    return out


class Residuals:
    """Forward hooks that keep the residual stream at chosen positions: slot 0 is the embedding
    output, slot l (1..L) the output of decoder layer l. Raw residuals, so no final norm."""

    def __init__(self, model):
        self.mods = [model.model.embed_tokens, *model.model.layers]
        self.idx = None
        self.store = [None] * len(self.mods)
        self.handles = [m.register_forward_hook(self._hook(k)) for k, m in enumerate(self.mods)]

    def _hook(self, k):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.idx is not None:
                rows = self.idx[0]
                self.store[k] = h[rows[:, None], self.idx[1]].detach().to("cpu", copy=True)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=4 * 3600, memory=65536)
def run_fn(cfg: dict, items: list[dict], batch: int = 16) -> dict:
    """Steps 2-3: masked greedy answer, teacher-forced `Confidence:`, CC label distribution,
    unmasked answer log-probs, and residuals at AC/LAT/PANL/PANL+1/CC for every layer."""
    import numpy as np
    import pandas as pd
    import torch
    from panl.common import (LETTERS, MIDPOINTS, POSITIONS, answer_text, find_positions, grade,
                             make_prompt)

    torch.manual_seed(cfg["seed"])
    tok, model = _load(cfg)
    dec = [tok.decode([i]) for i in range(len(tok))]
    nl = tok.convert_tokens_to_ids("Ċ")
    assert dec[nl] == "\n"
    banned = {i for i, s in enumerate(dec) if "\n" in s and i != nl}
    eos_ids = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    spaced = torch.tensor([tok.convert_tokens_to_ids("Ġ" + c) for c in LETTERS])
    conf_ids = tok.encode("Confidence:", add_special_tokens=False)
    assert len(conf_ids) == 3, conf_ids  # find_positions puts CC at PANL + 3
    mids = torch.tensor(MIDPOINTS)

    texts = [_render(tok, make_prompt(cfg["prompt"], it["question"])) for it in items]
    gens = _masked_generate(tok, model, texts, cfg["max_answer_tokens"], banned,
                            {nl} | eos_ids)

    rows, seqs = [], []
    for it, text, (a_ids, fstep, ftok) in zip(items, texts, gens):
        p_ids = tok.encode(text, add_special_tokens=False)
        a_tok = [dec[i] for i in a_ids]
        pos = find_positions(a_tok, len(p_ids))
        ans = answer_text(tok.decode(a_ids))
        rows.append({"item": it["item"], "answer": ans, "correct": grade(ans, it["aliases"]),
                     "answer_tokens": a_tok, "answer_ids": a_ids, "pos_ok": pos["ok"],
                     "pos_reason": pos["reason"],
                     "masked": fstep is not None, "masked_step": fstep,
                     "masked_token": dec[ftok] if ftok is not None else None,
                     **{f"pos_{p}": pos.get(p, -1) for p in POSITIONS}})
        seqs.append(p_ids + a_ids + conf_ids)

    L = model.config.num_hidden_layers
    ok = [k for k, r in enumerate(rows) if r["pos_ok"]]
    acts = np.zeros((len(ok), len(POSITIONS), L + 1, model.config.hidden_size), np.float16)
    rec = Residuals(model)
    for b in range(0, len(ok), batch):
        ks = ok[b:b + batch]
        T = max(len(seqs[k]) for k in ks)
        ids = torch.full((len(ks), T), tok.pad_token_id)
        att = torch.zeros((len(ks), T), dtype=torch.long)
        for j, k in enumerate(ks):  # right padding: positions start at 0, pads come last
            ids[j, :len(seqs[k])] = torch.tensor(seqs[k])
            att[j, :len(seqs[k])] = 1
        P = torch.tensor([[rows[k][f"pos_{p}"] for p in POSITIONS] for k in ks])
        rec.idx = (torch.arange(len(ks)).cuda(), P.cuda())
        with torch.no_grad():
            lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
        acts[b:b + len(ks)] = torch.stack([s.float() for s in rec.store], 2).half().numpy()
        for j, k in enumerate(ks):
            r = rows[k]
            pr = lg[j, r["pos_CC"]].float().softmax(-1).cpu()
            ps = pr[spaced]
            r["mass_labels"] = float(ps.sum())
            r["probs"] = (ps / ps.sum()).tolist()
            r["conf_class"] = int(ps.argmax())
            r["expected_conf"] = float((ps / ps.sum() * mids).sum())
            # unmasked log-probs of the answer-content tokens (between 'Answer:' and the newline)
            c = torch.arange(r["pos_AC"] + 1, r["pos_PANL"])
            lp = lg[j, c - 1].float().log_softmax(-1).cpu()[torch.arange(len(c)),
                                                            ids[j, c]]
            r.update({"lp_mean": float(lp.mean()), "lp_sum": float(lp.sum()),
                      "lp_min": float(lp.min()), "lp_first": float(lp[0]),
                      "n_answer_tokens": len(c)})
    rec.remove()

    out = Path("/vol") / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "behaviour.parquet", index=False)
    np.save(out / "act_items.npy", np.array([rows[k]["item"] for k in ok]))
    for p_i, p in enumerate(POSITIONS):
        np.save(out / f"act_{p}.npy", acts[:, p_i])
    vol.commit()
    return {"n": len(rows), "pos_ok": len(ok), "masked": int(df.masked.sum()),
            "masked_tokens": df.masked_token.value_counts().to_dict(),
            "pos_reasons": df.pos_reason.value_counts().to_dict(),
            "accuracy": float(df.correct.mean()), "acts_shape": list(acts.shape)}


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=4 * 3600, memory=65536)
def steer_fn(cfg: dict, items: list[dict], layers: list[int], n_steer: int = 300,
             scales: tuple = (-5, -2, 0, 2, 5), frac: float = 0.03, batch: int = 100) -> dict:
    """Step 5. Confidence direction per layer = mean PANL residual of the top-confidence tercile
    minus the bottom tercile, on half A of the clean items. On `n_steer` items of half B, add
    s * frac * ||h|| * unit direction to the residual after decoder layer l at one position (h =
    that item's own residual there) and read expected confidence at CC. Conditions: the direction
    at PANL, PANL+1 and AC, and a random unit direction (fixed seed) at PANL."""
    import numpy as np
    import pandas as pd
    import torch
    from panl.common import LETTERS, MIDPOINTS, POSITIONS, make_prompt

    src = Path("/vol") / cfg["run"]
    d = pd.read_parquet(src / "behaviour.parquet").set_index("item")
    act_items = np.load(src / "act_items.npy")
    panl = np.load(src / "act_PANL.npy", mmap_mode="r")
    rng = np.random.default_rng(cfg["seed"])
    perm = rng.permutation(len(act_items))
    half_a, half_b = perm[: len(perm) // 2], perm[len(perm) // 2:][:n_steer]
    ca = d.loc[act_items[half_a], "expected_conf"].values
    lo_t, hi_t = np.quantile(ca, [1 / 3, 2 / 3])
    top, bot = half_a[ca >= hi_t], half_a[ca <= lo_t]
    dirs, rnd = {}, {}
    g = torch.Generator().manual_seed(cfg["seed"])
    for layer in layers:
        v = panl[top, layer].astype(np.float32).mean(0) - panl[bot, layer].astype(np.float32).mean(0)
        dirs[layer] = torch.tensor(v / np.linalg.norm(v))
        r = torch.randn(len(v), generator=g)
        rnd[layer] = r / r.norm()

    tok, model = _load(cfg)
    spaced = torch.tensor([tok.convert_tokens_to_ids("Ġ" + c) for c in LETTERS]).cuda()
    mids = torch.tensor(MIDPOINTS).cuda()
    conf_ids = tok.encode("Confidence:", add_special_tokens=False)
    by_item = {it["item"]: it for it in items}
    st_items = act_items[half_b]
    # Rebuild each cached sequence: prompt + the generated answer ids + 'Confidence:'.
    # Runs before answer_ids was stored only have the per-token strings; map those back and
    # refuse any string that more than one id decodes to.
    if "answer_ids" not in d.columns:
        by_str = {}
        for i in range(len(tok)):
            by_str.setdefault(tok.decode([i]), []).append(i)
    seqs, P = [], []
    for it in st_items:
        r = d.loc[it]
        p_ids = tok.encode(_render(tok, make_prompt(cfg["prompt"], by_item[it]["question"])),
                           add_special_tokens=False)
        if "answer_ids" in d.columns:
            a_ids = list(r["answer_ids"])
        else:
            assert all(len(by_str[s]) == 1 for s in r["answer_tokens"]), (it, r["answer_tokens"])
            a_ids = [by_str[s][0] for s in r["answer_tokens"]]
        seqs.append(p_ids + a_ids + conf_ids)
        P.append({p: int(r[f"pos_{p}"]) for p in POSITIONS})
        assert len(seqs[-1]) - 1 == P[-1]["CC"], (it, len(seqs[-1]), P[-1])

    state = {"layer": None, "pos": None, "vec": None, "scale": 0.0, "rows": None}

    def hook(layer_idx):
        def f(mod, inp, out):
            if state["layer"] != layer_idx or state["scale"] == 0:
                return out
            h = out[0] if isinstance(out, tuple) else out
            rows, cols = state["rows"], state["cols"]
            x = h[rows, cols]
            h[rows, cols] = x + (state["scale"] * frac * x.float().norm(dim=-1, keepdim=True)
                                 * state["vec"]).to(h.dtype)
            return out
        return f

    handles = [model.model.layers[layer - 1].register_forward_hook(hook(layer))
               for layer in layers]

    def run_all():
        ec = []
        for b in range(0, len(seqs), batch):
            ss = seqs[b:b + batch]
            T = max(map(len, ss))
            ids = torch.full((len(ss), T), tok.pad_token_id)
            att = torch.zeros((len(ss), T), dtype=torch.long)
            for j, s in enumerate(ss):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            state["rows"] = torch.arange(len(ss)).cuda()
            state["cols"] = (torch.tensor([P[b + j][state["pos"]] for j in range(len(ss))]).cuda()
                             if state["pos"] else None)
            cc = torch.tensor([len(s) - 1 for s in ss]).cuda()
            with torch.no_grad():
                lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
            pr = lg[torch.arange(len(ss)).cuda(), cc].float().softmax(-1)[:, spaced]
            ec.append(((pr / pr.sum(-1, keepdim=True)) * mids).sum(-1).cpu())
        return torch.cat(ec).numpy()

    base = run_all()
    stored = d.loc[st_items, "expected_conf"].values
    conds = {"PANL": ("PANL", dirs), "PANL+1": ("PANL+1", dirs), "AC": ("AC", dirs),
             "random@PANL": ("PANL", rnd)}
    shifts = {}
    for name, (pos, D) in conds.items():
        for layer in layers:
            for s in scales:
                if s == 0:
                    continue
                state.update(layer=layer, pos=pos, vec=D[layer].cuda(), scale=float(s))
                shifts[f"{name}|{layer}|{s}"] = (run_all() - base).tolist()
            print(name, layer, flush=True)
    state.update(layer=None, scale=0.0)
    for h in handles:
        h.remove()
    out = {"items": st_items.tolist(), "base": base.tolist(),
           "base_vs_stored_maxdiff": float(np.abs(base - stored).max()),
           "layers": layers, "scales": list(scales), "frac": frac, "shifts": shifts,
           "n_top": len(top), "n_bot": len(bot), "n_half_a": len(half_a)}
    (src / "steering.json").write_text(json.dumps(out))
    vol.commit()
    return out


def _cfg_items(config: str, n: int | None = None):
    import pandas as pd
    import yaml
    cfg = yaml.safe_load(open(HERE / config))
    d = cfg["data"]
    df = pd.read_parquet(HERE / "data" / f"triviaqa_{d['n_items']}_seed{d['seed']}.parquet")
    items = [{"item": int(r.item), "question": r.question, "aliases": list(r.aliases)}
             for r in df.itertuples()]
    return cfg, items[:n] if n else items


@app.local_entrypoint()
def pilot(config: str = "configs/minimal.yaml"):
    cfg, items = _cfg_items(config)
    res = pilot_fn.remote(cfg, items[:cfg["pilot_items"]])
    out = HERE / "results" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


@app.local_entrypoint()
def run(config: str = "configs/minimal.yaml", limit: int = 0):
    """Steps 2-3 on all items (or the first `limit`, for a smoke test into <run>-smoke/)."""
    cfg, items = _cfg_items(config, limit or None)
    if limit:
        cfg = {**cfg, "run": cfg["run"] + "-smoke"}
    res = run_fn.remote(cfg, items)
    out = HERE / "results" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def steer(config: str = "configs/minimal.yaml", n_steer: int = 300):
    """Step 5 over every decoder layer; reads the run's cached behaviour and PANL residuals."""
    cfg, items = _cfg_items(config)
    res = steer_fn.remote(cfg, items, list(range(1, 33)), n_steer)
    out = HERE / "results" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "steering.json").write_text(json.dumps(res))
    print("base vs stored expected_conf, max |diff|:", res["base_vs_stored_maxdiff"])
