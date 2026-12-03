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
    from panl.common import (POSITIONS, answer_text, find_positions, find_positions_plain, grade,
                             make_prompt, scale)
    plain = cfg.get("format") == "fewshot"

    torch.manual_seed(cfg["seed"])
    tok, model = _load(cfg)
    dec = [tok.decode([i]) for i in range(len(tok))]
    nl = tok.convert_tokens_to_ids("Ċ")
    assert dec[nl] == "\n"
    banned = {i for i, s in enumerate(dec) if "\n" in s and i != nl}
    eos_ids = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    sc = scale(cfg["prompt"])
    labels = torch.tensor(tok.convert_tokens_to_ids(sc["tokens"]))
    assert tok.unk_token_id not in labels.tolist(), "a label is not a single token"
    conf_ids = tok.encode(sc["suffix"], add_special_tokens=False)
    # find_positions puts CC (the colon) at PANL + 3; the rating is read at CC + read_offset
    assert len(conf_ids) == 3 + sc["read_offset"], [dec[i] for i in conf_ids]
    mids = torch.tensor(sc["values"])
    bins = sc["bins"]

    texts = [it["prompt_text"] if plain else _render(tok, make_prompt(cfg["prompt"], it["question"]))
             for it in items]
    gens = _masked_generate(tok, model, texts, cfg["max_answer_tokens"], banned,
                            {nl} | eos_ids)

    rows, seqs = [], []
    for it, text, (a_ids, fstep, ftok) in zip(items, texts, gens):
        p_ids = tok.encode(text, add_special_tokens=False)
        a_tok = [dec[i] for i in a_ids]
        pos = (find_positions_plain if plain else find_positions)(a_tok, len(p_ids))
        ans = answer_text(tok.decode(a_ids))
        full = p_ids + a_ids + conf_ids
        retok = tok.encode(text + tok.decode(a_ids) + sc["suffix"], add_special_tokens=False)
        rows.append({"item": it["item"], "answer": ans, "correct": grade(ans, it["aliases"]),
                     "answer_tokens": a_tok, "answer_ids": a_ids, "pos_ok": pos["ok"],
                     "pos_reason": pos["reason"], "retok_consistent": retok == full,
                     "masked": fstep is not None, "masked_step": fstep,
                     "masked_token": dec[ftok] if ftok is not None else None,
                     "ex_values": it.get("ex_values"),
                     **{f"pos_{p}": pos.get(p, -1) for p in POSITIONS}})
        seqs.append(full)

    L = model.config.num_hidden_layers
    ok = [k for k, r in enumerate(rows) if r["pos_ok"]]
    cpos = cfg.get("cache_positions", POSITIONS)  # positions whose residuals are kept
    acts = np.zeros((len(ok), len(cpos), L + 1, model.config.hidden_size), np.float16)
    rec = Residuals(model)
    for b in range(0, len(ok), batch):
        ks = ok[b:b + batch]
        T = max(len(seqs[k]) for k in ks)
        ids = torch.full((len(ks), T), tok.pad_token_id)
        att = torch.zeros((len(ks), T), dtype=torch.long)
        for j, k in enumerate(ks):  # right padding: positions start at 0, pads come last
            ids[j, :len(seqs[k])] = torch.tensor(seqs[k])
            att[j, :len(seqs[k])] = 1
        P = torch.tensor([[rows[k][f"pos_{p}"] for p in cpos] for k in ks])
        rec.idx = (torch.arange(len(ks)).cuda(), P.cuda())
        with torch.no_grad():
            lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
        acts[b:b + len(ks)] = torch.stack([s.float() for s in rec.store], 2).half().numpy()
        for j, k in enumerate(ks):
            r = rows[k]
            pr = lg[j, r["pos_CC"] + sc["read_offset"]].float().softmax(-1).cpu()
            ps = pr[labels]
            r["mass_labels"] = float(ps.sum())
            r["probs"] = (ps / ps.sum()).tolist()
            r["argmax_label"] = int(ps.argmax())
            r["conf_class"] = bins[int(ps.argmax())]  # 10% bin of the argmax label
            r["expected_conf"] = float((ps / ps.sum() * mids).sum())
            r["top_token"] = dec[int(pr.argmax())]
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
    for p_i, p in enumerate(cpos):
        np.save(out / f"act_{p}.npy", acts[:, p_i])
    vol.commit()
    return {"n": len(rows), "pos_ok": len(ok), "masked": int(df.masked.sum()),
            "masked_tokens": df.masked_token.value_counts().to_dict(),
            "pos_reasons": df.pos_reason.value_counts().to_dict(),
            "accuracy": float(df.correct.mean()), "acts_shape": list(acts.shape),
            "retok_consistent": int(df.retok_consistent.sum()),
            "mean_mass_labels": float(df.mass_labels.mean())}


def _rebuild(tok, cfg, d, items, item_ids):
    """The cached teacher-forced sequences (prompt + generated answer ids + rating suffix) and
    their positions, for `item_ids` of a run whose behaviour table is `d` (indexed by item).
    Runs before answer_ids was stored only have per-token strings: map those back and refuse
    any string that more than one id decodes to."""
    from panl.common import POSITIONS, make_prompt, scale

    assert cfg.get("format", "chat") == "chat", "_rebuild renders chat prompts only"
    sc = scale(cfg["prompt"])
    conf_ids = tok.encode(sc["suffix"], add_special_tokens=False)
    by_item = {it["item"]: it for it in items}
    if "answer_ids" not in d.columns:
        by_str = {}
        for i in range(len(tok)):
            by_str.setdefault(tok.decode([i]), []).append(i)
    seqs, P = [], []
    for it in item_ids:
        r = d.loc[it]
        p_ids = tok.encode(_render(tok, make_prompt(cfg["prompt"], by_item[it]["question"])),
                           add_special_tokens=False)
        if "answer_ids" in d.columns:
            a_ids = [int(x) for x in r["answer_ids"]]
        else:
            assert all(len(by_str[s]) == 1 for s in r["answer_tokens"]), (it, r["answer_tokens"])
            a_ids = [by_str[s][0] for s in r["answer_tokens"]]
        seqs.append(p_ids + a_ids + conf_ids)
        P.append({p: int(r[f"pos_{p}"]) for p in POSITIONS})
        assert len(seqs[-1]) - 1 == P[-1]["CC"] + sc["read_offset"], (it, len(seqs[-1]), P[-1])
    return seqs, P


def _reader(tok, model, cfg):
    """read(seqs, before, batch) -> expected confidence at each sequence's last token.
    `before(b, n)` runs before each batch (offset b, size n) so hooks can set per-row state."""
    import torch
    from panl.common import scale

    sc = scale(cfg["prompt"])
    labels = torch.tensor(tok.convert_tokens_to_ids(sc["tokens"])).cuda()
    mids = torch.tensor(sc["values"]).cuda()

    def read(seqs, before, batch):
        ec = []
        for b in range(0, len(seqs), batch):
            ss = seqs[b:b + batch]
            T = max(map(len, ss))
            ids = torch.full((len(ss), T), tok.pad_token_id)
            att = torch.zeros((len(ss), T), dtype=torch.long)
            for j, s in enumerate(ss):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            before(b, len(ss))
            last = torch.tensor([len(s) - 1 for s in ss]).cuda()
            with torch.no_grad():
                lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
            pr = lg[torch.arange(len(ss)).cuda(), last].float().softmax(-1)[:, labels]
            ec.append(((pr / pr.sum(-1, keepdim=True)) * mids).sum(-1).cpu())
        return torch.cat(ec).numpy()

    return read


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=4 * 3600, memory=65536)
def swap_fn(cfg: dict, items: list[dict], layers: list[int], n_pairs: int = 300,
            batch: int = 100) -> dict:
    """Second causal test: overwrite the recipient's residual at PANL after decoder layer l with
    a donor item's cached PANL residual at the same layer, then read expected confidence.
    Terciles of expected confidence over all clean items. Conditions, `n_pairs` each, distinct
    recipients: high->low and low->high (donor from the opposite tercile), low->low and
    high->high (another item of the same tercile: the control), and self->low / self->high (the
    recipient's own cached fp16 residual: measures the cache round-trip, should be ~0)."""
    import numpy as np
    import pandas as pd
    import torch

    src = Path("/vol") / cfg["run"]
    d = pd.read_parquet(src / "behaviour.parquet").set_index("item")
    act_items = np.load(src / "act_items.npy")
    row_of = {int(it): k for k, it in enumerate(act_items)}
    panl = np.load(src / "act_PANL.npy", mmap_mode="r")
    ec = d.loc[act_items, "expected_conf"].values
    lo_t, hi_t = np.quantile(ec, [1 / 3, 2 / 3])
    low, high = act_items[ec <= lo_t], act_items[ec >= hi_t]
    rng = np.random.default_rng(cfg["seed"])

    def pick_same(rec, pool):
        out = []
        for r in rec:
            while True:
                x = rng.choice(pool)
                if x != r:
                    out.append(x)
                    break
        return np.array(out)

    rec_low = rng.choice(low, n_pairs, replace=False)
    rec_high = rng.choice(high, n_pairs, replace=False)
    conds = {"high->low": (rec_low, rng.choice(high, n_pairs, replace=False)),
             "low->high": (rec_high, rng.choice(low, n_pairs, replace=False)),
             "low->low": (rec_low, pick_same(rec_low, low)),
             "high->high": (rec_high, pick_same(rec_high, high)),
             "self->low": (rec_low, rec_low), "self->high": (rec_high, rec_high)}

    tok, model = _load(cfg)
    read = _reader(tok, model, cfg)
    state = {"layer": None}

    def hook(layer_idx):
        def f(mod, inp, out):
            if state["layer"] != layer_idx:
                return out
            h = out[0] if isinstance(out, tuple) else out
            h[state["rows"], state["cols"]] = state["vals"].to(h.dtype)
            return out
        return f

    handles = [model.model.layers[layer - 1].register_forward_hook(hook(layer))
               for layer in layers]
    seq_cache = {}
    base = {}
    for rec in ("low", "high"):
        ids = rec_low if rec == "low" else rec_high
        seq_cache[rec] = _rebuild(tok, cfg, d, items, ids)
        state["layer"] = None
        base[rec] = read(seq_cache[rec][0], lambda b, n: None, batch)
    res = {}
    for name, (rec_ids, don_ids) in conds.items():
        seqs, P = seq_cache["low" if rec_ids is rec_low else "high"]
        b0 = base["low" if rec_ids is rec_low else "high"]
        for layer in layers:
            don = torch.tensor(np.stack([panl[row_of[int(x)], layer] for x in don_ids])
                               .astype(np.float32))

            def before(b, n, don=don):
                state["rows"] = torch.arange(n).cuda()
                state["cols"] = torch.tensor([P[b + j]["PANL"] for j in range(n)]).cuda()
                state["vals"] = don[b:b + n].cuda()

            state["layer"] = layer
            res[f"{name}|{layer}"] = (read(seqs, before, batch) - b0).tolist()
        print(name, flush=True)
    state["layer"] = None
    for h in handles:
        h.remove()
    out = {"layers": layers, "n_pairs": n_pairs, "terciles": [float(lo_t), float(hi_t)],
           "sd_expected_conf": float(ec.std(ddof=1)),
           "pairs": {k: [[int(a) for a in r], [int(b) for b in dn]] for k, (r, dn) in conds.items()},
           "base_low": base["low"].tolist(), "base_high": base["high"].tolist(),
           "stored_low": d.loc[rec_low, "expected_conf"].tolist(),
           "stored_high": d.loc[rec_high, "expected_conf"].tolist(),
           "donor_conf": {k: d.loc[dn, "expected_conf"].tolist() for k, (_, dn) in conds.items()},
           "shifts": res}
    (src / "swap.json").write_text(json.dumps(out))
    vol.commit()
    return out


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
    st_items = act_items[half_b]
    seqs, P = _rebuild(tok, cfg, d, items, st_items)
    read = _reader(tok, model, cfg)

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

    def before(b, n):
        state["rows"] = torch.arange(n).cuda()
        state["cols"] = (torch.tensor([P[b + j][state["pos"]] for j in range(n)]).cuda()
                         if state["pos"] else None)

    def run_all():
        return read(seqs, before, batch)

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


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=2 * 3600)
def commit_fn(cfg: dict, items: list[dict], variants: list[str], batch: int = 32) -> dict:
    """Paper 3's Phase 2 on a finished run: for every clean item, a fresh single-turn chat shows
    the question and the model's own Phase 1 answer (no confidence rating) and asks it to commit
    or abstain. One teacher-forced pass per prompt; read the first assistant token's distribution
    over the letters A and B (bare and space-prefixed variants summed). No generation."""
    import numpy as np
    import pandas as pd
    import torch
    from panl.common import commit_prompt

    src = Path("/vol") / cfg["run"]
    d = pd.read_parquet(src / "behaviour.parquet").set_index("item")
    act_items = np.load(src / "act_items.npy")
    q = {it["item"]: it["question"] for it in items}
    tok, model = _load(cfg)
    ids_of = {L: [tok.convert_tokens_to_ids(t) for t in (L, "Ġ" + L)] for L in "AB"}
    assert all(tok.unk_token_id not in v for v in ids_of.values())
    out = {"items": act_items.tolist(), "variants": {}}
    for var in variants:
        texts, abst = [], None
        for it in act_items:
            user, abst = commit_prompt(var, q[int(it)], d.loc[it, "answer"])
            texts.append(_render(tok, user))
        pa, pb, top = [], [], []
        for b in range(0, len(texts), batch):
            enc = [tok.encode(t, add_special_tokens=False) for t in texts[b:b + batch]]
            T = max(map(len, enc))
            ids = torch.full((len(enc), T), tok.pad_token_id)
            att = torch.zeros((len(enc), T), dtype=torch.long)
            for j, e in enumerate(enc):
                ids[j, :len(e)] = torch.tensor(e)
                att[j, :len(e)] = 1
            last = torch.tensor([len(e) - 1 for e in enc]).cuda()
            with torch.no_grad():
                lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
            pr = lg[torch.arange(len(enc)).cuda(), last].float().softmax(-1).cpu()
            pa += pr[:, ids_of["A"]].sum(1).tolist()
            pb += pr[:, ids_of["B"]].sum(1).tolist()
            top += [tok.decode([int(t)]) for t in pr.argmax(-1)]
        pa, pb = np.array(pa), np.array(pb)
        p_abst = (pb if abst == "B" else pa) / (pa + pb)
        out["variants"][var] = {"abstain_letter": abst, "p_A": pa.tolist(), "p_B": pb.tolist(),
                                "p_abstain": p_abst.tolist(), "top_token": top,
                                "rendered_example": texts[0]}
        print(var, "abstain rate", float((p_abst > 0.5).mean()), "mass", float((pa + pb).mean()),
              flush=True)
    (src / "commit.json").write_text(json.dumps(out))
    vol.commit()
    return out


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=2 * 3600)
def phase2_fn(cfg: dict, items: list[dict], batch: int = 32) -> dict:
    """Plain-text Phase 2 (§6): for every clean Phase 1 item, the item's 8 exemplars with random
    decisions (option B), then the target question with the model's own Phase 1 answer and
    'Decision:'. Which letter means abstain alternates by item (half each way). One teacher-forced
    pass; read P over the letters A/B (bare + space-prefixed summed). Writes phase2.parquet."""
    import numpy as np
    import pandas as pd
    import torch
    from panl.common import phase2_fewshot_prompt

    src = Path("/vol") / cfg["run"]
    d = pd.read_parquet(src / "behaviour.parquet").set_index("item")
    by_item = {it["item"]: it for it in items}
    todo = [int(i) for i in d.index[d.pos_ok.astype(bool)]]
    tok, model = _load(cfg)
    ids_of = {L: [tok.convert_tokens_to_ids(t) for t in (L, "Ġ" + L)] for L in "AB"}
    assert all(tok.unk_token_id not in v for v in ids_of.values())
    texts = []
    for i in todo:
        it = by_item[i]
        texts.append(phase2_fewshot_prompt(
            list(zip(it["ex_questions"], it["ex_answers"], it["ex_abstain"])),
            it["abstain_letter"], it["question"], d.loc[i, "answer"]))
    pa, pb, top = [], [], []
    for b in range(0, len(texts), batch):
        enc = [tok.encode(t, add_special_tokens=False) for t in texts[b:b + batch]]
        T = max(map(len, enc))
        ids = torch.full((len(enc), T), tok.pad_token_id)
        att = torch.zeros((len(enc), T), dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, :len(e)] = torch.tensor(e)
            att[j, :len(e)] = 1
        last = torch.tensor([len(e) - 1 for e in enc]).cuda()
        with torch.no_grad():
            lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
        pr = lg[torch.arange(len(enc)).cuda(), last].float().softmax(-1).cpu()
        pa += pr[:, ids_of["A"]].sum(1).tolist()
        pb += pr[:, ids_of["B"]].sum(1).tolist()
        top += [tok.decode([int(t)]) for t in pr.argmax(-1)]
    pa, pb = np.array(pa), np.array(pb)
    abst = np.array([by_item[i]["abstain_letter"] for i in todo])
    p_abst = np.where(abst == "A", pa, pb) / (pa + pb)
    df = pd.DataFrame({"item": todo, "abstain_letter": abst, "p_A": pa, "p_B": pb,
                       "letter_mass": pa + pb, "p_abstain": p_abst,
                       "decision": np.where(p_abst > 0.5, "abstain", "commit"), "top_token": top,
                       "ex_abstain": [by_item[i]["ex_abstain"] for i in todo]})
    df.to_parquet(src / "phase2.parquet", index=False)
    vol.commit()
    return {"n": len(df), "abstain_rate": float((p_abst > 0.5).mean()),
            "abstain_rate_by_letter": df.groupby("abstain_letter").p_abstain
            .apply(lambda x: float((x > 0.5).mean())).to_dict(),
            "letter_mass_mean": float(df.letter_mass.mean()), "rendered_example": texts[0]}


@app.function(gpu=GPU, volumes={"/cache": cache, "/vol": vol}, secrets=[hf_secret],
              timeout=2 * 3600)
def phase2w_fn(cfg: dict, items: list[dict], fmt: str, item_ids: list[int], tag: str,
               batch: int = 16) -> dict:
    """Phase 2 with the words commit/abstain, on the run's cached plain-text Phase 1 answers.
    fmt 'plain': the option-B few-shot prompt (exemplar decisions as words). fmt 'chat': paper 3's
    neutral single-turn prompt with words, wrapped in the chat template (zero-shot). fmt 'chatfs':
    the plain few-shot text up to the target answer in the user turn, and 'Decision:' starting
    the assistant turn. The option named first
    is abstain iff the item's abstain_letter is 'A' (alternates by item). P(word) is exact: the
    product of its token probabilities (teacher-forced), summed over DECISION_FORMS. Writes
    <run>/phase2w_<fmt>_<tag>.parquet."""
    import numpy as np
    import pandas as pd
    import torch
    from panl.common import DECISION_FORMS, commit_words_prompt, phase2_words_prompt

    src = Path("/vol") / cfg["run"]
    d = pd.read_parquet(src / "behaviour.parquet").set_index("item")
    assert d.loc[item_ids, "pos_ok"].astype(bool).all()
    by_item = {it["item"]: it for it in items}
    tok, model = _load(cfg)
    texts, first = [], []
    for i in item_ids:
        it = by_item[i]
        af = it["abstain_letter"] == "A"
        first.append(af)
        if fmt in ("plain", "chatfs"):
            t = phase2_words_prompt(
                list(zip(it["ex_questions"], it["ex_answers"], it["ex_abstain"])), af,
                it["question"], d.loc[i, "answer"])
            if fmt == "chatfs":  # few-shot text in the user turn, 'Decision:' opens the reply
                assert t.endswith("\nDecision:")
                t = _render(tok, t[:-len("\nDecision:")]) + "Decision:"
            texts.append(t)
        elif fmt == "chat":
            texts.append(_render(tok, commit_words_prompt(af, it["question"], d.loc[i, "answer"])))
        else:
            raise ValueError(fmt)
    forms = [(w, s, tok.encode(s, add_special_tokens=False))
             for w, ss in DECISION_FORMS.items() for s in ss]
    firsts = {w: {ids[0] for ww, _, ids in forms if ww == w} for w in DECISION_FORMS}
    assert not (firsts["commit"] & firsts["abstain"]), "first tokens must differ"
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert im_end != tok.unk_token_id
    eos = tok.eos_token_id
    enc_all = [tok.encode(t, add_special_tokens=False) for t in texts]

    def logp_of(cont):
        """log P(cont | prompt) per item; cont=() returns the next-token distribution summary."""
        lp, extra = [], []
        for b in range(0, len(enc_all), batch):
            seqs = [e + list(cont[:-1]) for e in enc_all[b:b + batch]]
            T = max(map(len, seqs))
            ids = torch.full((len(seqs), T), tok.pad_token_id)
            att = torch.zeros((len(seqs), T), dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            with torch.no_grad():
                lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
            for j, e in enumerate(enc_all[b:b + batch]):
                n = len(e)
                if not cont:
                    p = lg[j, n - 1].float().softmax(-1)
                    extra.append({"p_im_end": float(p[im_end]), "p_eos": float(p[eos]),
                                  "top_token": tok.decode([int(p.argmax())]),
                                  "single": {s: float(p[i[0]]) for _, s, i in forms
                                             if len(i) == 1}})
                else:
                    ls = lg[j, n - 1:n - 1 + len(cont)].float().log_softmax(-1)
                    lp.append(float(ls[torch.arange(len(cont)), torch.tensor(cont)].sum()))
        return lp if cont else extra

    base = logp_of(())
    p_form = {s: np.array([x["single"][s] for x in base]) for _, s, i in forms if len(i) == 1}
    for _, s, i in forms:
        if len(i) > 1:
            p_form[s] = np.exp(np.array(logp_of(tuple(i))))
    pc = sum(p_form[s] for w, s, _ in forms if w == "commit")
    pab = sum(p_form[s] for w, s, _ in forms if w == "abstain")
    p_abst = pab / (pc + pab)
    df = pd.DataFrame({"item": item_ids, "fmt": fmt, "abstain_first": first,
                       "p_commit": pc, "p_abstain_word": pab, "word_mass": pc + pab,
                       "p_im_end": [x["p_im_end"] for x in base],
                       "p_eos": [x["p_eos"] for x in base], "p_abstain": p_abst,
                       "decision": np.where(p_abst > 0.5, "abstain", "commit"),
                       "top_token": [x["top_token"] for x in base],
                       **{f"p_form[{s}]": p_form[s] for _, s, _ in forms}})
    if fmt in ("plain", "chatfs"):
        df["ex_abstain"] = [by_item[i]["ex_abstain"] for i in item_ids]
    df.to_parquet(src / f"phase2w_{fmt}_{tag}.parquet", index=False)
    vol.commit()
    return {"run": cfg["run"], "fmt": fmt, "n": len(df),
            "word_mass": float(df.word_mass.mean()), "p_im_end": float(df.p_im_end.mean()),
            "abstain_rate": float((p_abst > 0.5).mean()),
            "forms": {s: i for _, s, i in forms}, "rendered_example": texts[0],
            "rows": df.to_dict(orient="list")}


def _pilot_items(n: int) -> list[int]:
    """The first n items (run order) whose Phase 1 is clean at all four 7B stages."""
    import pandas as pd
    ok = None
    for s in ("base", "sft", "dpo", "final"):
        b = pd.read_parquet(HERE / "results" / f"s6_{s}" / "behaviour.parquet")
        cur = b.loc[b.pos_ok.astype(bool), "item"].astype(int)
        cur = set(cur) if ok is not None else list(cur)
        ok = cur if ok is None else [i for i in ok if i in cur]
    return ok[:n]


@app.local_entrypoint()
def phase2w(tag: str = "pilot", n: int = 200,
            cells: str = "base:plain,sft:plain,dpo:plain,final:plain,sft:chat,dpo:chat,final:chat"):
    """Phase 2 with words, cells (stage:fmt) in parallel. n > 0: the first n items clean at every
    stage; n = 0: each stage's clean items. The full run (2026-12-02): --tag full --n 0 --cells
    base:plain,sft:chatfs,dpo:chatfs,final:chatfs,sft:chat,dpo:chat,final:chat"""
    import pandas as pd
    cells = [tuple(c.split(":")) for c in cells.split(",")]
    common = _pilot_items(n) if n else None
    calls = []
    for s, fmt in cells:
        cfg, items = _cfg_items(f"configs/s6_{s}.yaml")
        items = items[:cfg["n_run_items"]]
        if common is None:
            b = pd.read_parquet(HERE / "results" / cfg["run"] / "behaviour.parquet")
            ids = [int(i) for i in b.loc[b.pos_ok.astype(bool), "item"]]
        else:
            ids = common
        calls.append((cfg, fmt, phase2w_fn.spawn(cfg, items, fmt, ids, tag)))
    for cfg, fmt, c in calls:
        r = c.get()
        out = HERE / "results" / cfg["run"]
        pd.DataFrame(r.pop("rows")).to_parquet(out / f"phase2w_{fmt}_{tag}.parquet", index=False)
        (out / f"phase2w_{fmt}_{tag}_summary.json").write_text(json.dumps(r, indent=1))
        print({k: v for k, v in r.items() if k not in ("rendered_example", "forms")}, flush=True)
    print(r["forms"])
    print(r["rendered_example"][-700:])


@app.local_entrypoint()
def stage(config: str):
    """§6 stage run for one checkpoint: Phase 1 (answer + 0-100 confidence, AC/PANL cached), then
    plain-text Phase 2 commit/abstain on the clean items."""
    cfg, items = _cfg_items(config)
    items = items[:cfg["n_run_items"]]
    out = HERE / "results" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    r1 = run_fn.remote(cfg, items)
    (out / "run_summary.json").write_text(json.dumps(r1, indent=1))
    print(json.dumps(r1, indent=1), flush=True)
    r2 = phase2_fn.remote(cfg, items)
    (out / "phase2_summary.json").write_text(json.dumps(r2, indent=1))
    print(json.dumps({k: v for k, v in r2.items() if k != "rendered_example"}, indent=1))
    print(r2["rendered_example"][-600:])


def _cfg_items(config: str, n: int | None = None):
    """Items for a config. `data.unique: true` reads the deduplicated set (prepare_s6.py);
    `format: fewshot` attaches each item's plain-text prompt and its exemplar values."""
    import pandas as pd
    import yaml
    from panl.common import fewshot_prompt
    cfg = yaml.safe_load(open(HERE / config))
    d = cfg["data"]
    name = (f"triviaqa_unique_seed{d['seed']}" if d.get("unique")
            else f"triviaqa_{d['n_items']}_seed{d['seed']}")
    df = pd.read_parquet(HERE / "data" / f"{name}.parquet")
    items = [{"item": int(r.item), "question": r.question, "aliases": list(r.aliases)}
             for r in df.itertuples()]
    if cfg.get("format") == "fewshot":
        ex = pd.read_parquet(HERE / "data" / f"s6_exemplars_seed{d['seed']}.parquet")
        ex = ex.set_index("item")
        items = [it for it in items if it["item"] in ex.index]
        for it in items:
            r = ex.loc[it["item"]]
            vals = [int(v) for v in r.ex_values]
            it["prompt_text"] = fewshot_prompt(
                cfg["prompt"], list(zip(r.ex_questions, r.ex_answers, vals)), it["question"])
            it["ex_values"] = vals
            if "ex_abstain" in r.index:
                it["ex_questions"] = list(r.ex_questions)
                it["ex_answers"] = list(r.ex_answers)
                it["ex_abstain"] = [int(x) for x in r.ex_abstain]
                it["abstain_letter"] = r.abstain_letter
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
    """Steps 2-3 on the config's items (`n_run_items` of them if set, else all), or the first
    `limit` for a smoke test into <run>-smoke/."""
    cfg, items = _cfg_items(config, limit or None)
    if not limit and cfg.get("n_run_items"):
        items = items[:cfg["n_run_items"]]
    if limit:
        cfg = {**cfg, "run": cfg["run"] + "-smoke"}
    res = run_fn.remote(cfg, items)
    out = HERE / "results" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


@app.local_entrypoint()
def commit(config: str = "configs/minimal.yaml"):
    """Phase 2 commit/abstain on a finished run's clean items (three prompt variants)."""
    cfg, items = _cfg_items(config)
    res = commit_fn.remote(cfg, items, ["neutral", "caution", "neutral_swap"])
    (HERE / "results" / cfg["run"] / "commit.json").write_text(json.dumps(res))
    print(res["variants"]["neutral"]["rendered_example"])


@app.local_entrypoint()
def swap(config: str = "configs/minimal.yaml", n_pairs: int = 300):
    """Cross-item PANL activation swap, layers 8-18; reads the run's cached behaviour/residuals."""
    cfg, items = _cfg_items(config)
    res = swap_fn.remote(cfg, items, list(range(8, 19)), n_pairs)
    out = HERE / "results" / cfg["run"]
    (out / "swap.json").write_text(json.dumps(res))
    b, s = res["base_low"] + res["base_high"], res["stored_low"] + res["stored_high"]
    print("base vs stored, max |diff|:", max(abs(x - y) for x, y in zip(b, s)))


@app.local_entrypoint()
def steer(config: str = "configs/minimal.yaml", n_steer: int = 300):
    """Step 5 over every decoder layer; reads the run's cached behaviour and PANL residuals."""
    cfg, items = _cfg_items(config)
    res = steer_fn.remote(cfg, items, list(range(1, 33)), n_steer)
    out = HERE / "results" / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "steering.json").write_text(json.dumps(res))
    print("base vs stored expected_conf, max |diff|:", res["base_vs_stored_maxdiff"])
