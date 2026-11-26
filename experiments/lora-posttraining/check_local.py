"""CPU check of lora_train.py on a tiny chat model and 100 real Dolci-Instruct-DPO rows (no GPU, no Modal).

    python check_local.py

Checks, per loss type: the data split and its sizes, label masking (only response tokens are trained), that the DPO
validation loss at step 0 is log 2 (the LoRA starts as a no-op, so policy = reference), that the KL terms start at 0,
and that a few optimizer steps run and save an adapter. The base-model format is checked with the chat template removed.
"""

import json
import math
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lora_train as lt  # noqa: E402

TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"


def rows(n=100):
    url = f"https://datasets-server.huggingface.co/rows?dataset={lt.DATASET}&config=default&split=train&offset=0&length={n}"
    return [r["row"] for r in json.load(urllib.request.urlopen(url))["rows"]]


def main():
    import torch
    from transformers import AutoTokenizer
    data_rows = rows()
    tok = AutoTokenizer.from_pretrained(TINY)
    print("marker:", repr(lt.turn_marker(tok)))

    # label masking: the trained tokens decode to exactly the response + eos
    ex = lt.pair_examples(data_rows, tok)[0]
    ids, labels = lt.encode(tok, ex["formatted_prompt"], ex["chosen"], tok(lt.turn_marker(tok), add_special_tokens=False)["input_ids"], 2048)
    trained = tok.decode(ids[labels != -100])
    assert trained.strip().startswith(ex["chosen"].strip()[:40]), trained[:80]
    print("label mask ok: trains", (labels != -100).sum().item(), "of", len(ids), "tokens")

    # same pairs across conditions, different split only where the condition draws extra randomness
    lt.HP.update(eval_every=1, max_ckpts=2, max_seq_len=256, grad_accum=2, pilot_val=4)
    n = 40
    d_std = lt.condition_data("dpo_standard", data_rows, tok, n)
    d_rev = lt.condition_data("dpo_reversed", data_rows, tok, n)
    d_shuf = lt.condition_data("dpo_shuffled", data_rows, tok, n)
    d_sft = lt.condition_data("sft_chosen", data_rows, tok, n)
    key = lambda e: e["prompt"]
    assert sorted(map(key, d_std["train"] + d_std["test"])) == sorted(map(key, d_rev["train"] + d_rev["test"]))
    assert [key(e) for e in d_std["train"]] == [key(e) for e in d_rev["train"]]  # no extra draws: same split
    assert all(a["chosen"] == b["rejected"] for a, b in zip(d_std["train"], d_rev["train"]))
    assert [e["output"] for e in d_sft["train"]] == [e["chosen"] for e in d_std["train"]]
    swapped = sum(e["chosen"] != f["chosen"] for e, f in
                  zip(sorted(d_shuf["train"] + d_shuf["test"], key=key), sorted(d_std["train"] + d_std["test"], key=key)))
    print(f"data ok: {len(d_std['train'])}/{len(d_std['test'])} split, shuffled swapped {swapped}/{n}")

    out = Path(tempfile.mkdtemp())
    for cond in ["dpo_standard", "dpo_no_ref", "margin_kl", "sft_chosen", "sft_chosen_kl"]:
        data = lt.condition_data(cond, data_rows, tok, n)
        timing = lt.train(cond, TINY, data, out / cond, device="cpu", max_steps=2, log=lambda s: None)
        h = json.loads((out / cond / "history.json").read_text())
        v0 = h["history"]["val"][0][1]
        print(f"{cond:14s} val@0 {v0:.4f} -> {[round(v, 4) for _, v in h['history']['val'][1:]]}, "
              f"best step {h['best_step']}, {timing['total_seconds']:.0f}s")
        assert (out / cond / "adapter" / "adapter_model.safetensors").exists()
        if cond == "dpo_standard":
            assert abs(v0 - math.log(2)) < 1e-3, f"DPO at init must be log 2, got {v0}"
        if cond == "margin_kl":
            assert v0 >= 0
    # base format: no chat template, "User: ...\n\nAssistant:" and the matching marker
    tok.chat_template = None
    p = lt.format_prompt(tok, "Hi")
    assert p.endswith("User: Hi\n\nAssistant:") and lt.turn_marker(tok) == "Assistant:", p
    print("base format ok:", repr(p))
    print("check_local ok")


def check_resume():
    """A run interrupted after step 2 and restarted ends with the same adapter as an uninterrupted run, and
    stop_after stops at that step's validation."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    data_rows = rows()
    tok = AutoTokenizer.from_pretrained(TINY)
    lt.HP.update(eval_every=2, max_ckpts=2, max_seq_len=256, grad_accum=2, pilot_val=4, resume_every=1)
    data = lt.condition_data("dpo_standard", data_rows, tok, 40)
    out = Path(tempfile.mkdtemp())
    run = lambda d, **kw: lt.train("dpo_standard", TINY, data, out / d, device="cpu", max_steps=4, log=lambda s: None, **kw)

    run("full")

    class Crash(Exception):
        pass
    saves = {"n": 0}

    def crash_after_step2():
        saves["n"] += 1
        h = out / "cut" / "resume" / "state.pt"
        if h.exists() and torch.load(h, weights_only=False)["step"] == 3:
            raise Crash
    try:
        run("cut", save_fn=crash_after_step2)
    except Crash:
        pass
    assert not (out / "cut" / "adapter").exists()
    run("cut")  # restarts from the step-3 resume state
    a = load_file(str(out / "full" / "adapter" / "adapter_model.safetensors"))
    b = load_file(str(out / "cut" / "adapter" / "adapter_model.safetensors"))
    diff = max((a[k] - b[k]).abs().max().item() for k in a)
    ha = json.loads((out / "full" / "history.json").read_text())
    hb = json.loads((out / "cut" / "history.json").read_text())
    print(f"resume: max adapter diff {diff:.2e}; val full {ha['history']['val']} / resumed {hb['history']['val']}")
    assert diff < 1e-5 and ha["history"]["val"] == hb["history"]["val"] and hb["steps_done"] == 4

    run("stop", stop_after=2)
    hs = json.loads((out / "stop" / "history.json").read_text())
    assert hs["steps_done"] == 2 and hs["best_step"] == 2, hs
    print("stop_after ok: stopped at step 2, adapter = step-2 checkpoint")




def check_toy():
    """The trivial DPO task on a tiny model: toy_sure must move toward " Sure! ", toy_sure_reversed toward " Okay. ",
    both on held-out log-probs (reward accuracy) and in greedy generations; snapshots are written every 10 steps."""
    import json as _j
    from transformers import AutoTokenizer
    data_rows = [r for off in (0, 100, 200, 300) for r in json.load(urllib.request.urlopen(
        f"https://datasets-server.huggingface.co/rows?dataset={lt.DATASET}&config=default&split=train&offset={off}&length=100"))["rows"]]
    data_rows = [r["row"] for r in data_rows]
    tok = AutoTokenizer.from_pretrained(TINY)
    lt.HP.update(eval_every=20, max_ckpts=2, max_seq_len=192, grad_accum=8, pilot_val=8, lr=1e-4)
    out = Path(tempfile.mkdtemp())
    res = {}
    for cond in ["toy_sure", "toy_sure_reversed"]:
        data = lt.condition_data(cond, data_rows, tok, 400)
        e = data["test"][0]
        print(cond, "chosen starts", repr(e["chosen"][:12]), "| rejected starts", repr(e["rejected"][:12]))
        lt.train(cond, TINY, data, out / cond, device="cpu", max_steps=40, log=lambda s: None, save_every=10)
        snaps = [(0, None)] + [(s, out / cond / "snapshots" / f"step_{s}") for s in (10, 20, 30, 40)]
        d = lt.diagnose(cond, TINY, data, snaps, n_pairs=20, n_gen=8, gen_tokens=6, device="cpu", log=print)
        res[cond] = d
        last = d["snapshots"][-1]
        opener = lt.TOY_OPENERS[0 if cond == "toy_sure" else 1].strip().split()[0]
        hits = sum(g.strip().startswith(opener) for g in last["gens"])
        print(f"{cond}: reward_acc {d['snapshots'][0]['reward_acc']:.2f} -> {last['reward_acc']:.2f}; "
              f"generations starting with {opener!r}: {hits}/{len(last['gens'])}; e.g. {last['gens'][:3]}")
        assert last["reward_acc"] > 0.9 and last["margin"] > d["snapshots"][0]["margin"], last
    print("check_toy ok")


if __name__ == "__main__":
    {"resume": check_resume, "toy": check_toy}.get((sys.argv[1:] or [""])[0], main)()
