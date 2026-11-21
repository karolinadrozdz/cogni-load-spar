"""Local CPU checks of entropy_kl.py (ENTROPY-SPEC.md Experiment B) on Qwen/Qwen3-0.6B, plus Olmo-3 tokenizer checks.

    ~/venvs/steer/bin/python test_entropy_kl_local.py
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import entropy_kl as ek
from steering_modal import HERE, load_model, render, trace_positions

MODEL = "Qwen/Qwen3-0.6B"
OLMO = "allenai/Olmo-3-32B-Think"


def sharpened(model, T):
    """model with logits z / T: the 'later' checkpoint of a pure-temperature change."""
    head = model.lm_head
    return SimpleNamespace(model=model.model, device=model.device, lm_head=lambda h: head(h) / T)


def test_hidden_path(model, ids):
    """final_hidden + lm_head reproduces the model's own logits."""
    ref = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
    z = model.lm_head(ek.final_hidden(model, ids)).float()
    print(f"hidden path vs forward logits: max |diff| {(z - ref).abs().max():.2e}")
    assert torch.allclose(z, ref, atol=1e-4)


def test_self(model, seqs):
    for ids, start in seqs:
        s = ek.sequence_stats(model, model, ids, start, chunk=7)  # small chunk: exercise the block loop
        print(f"self, {len(s['H_e'])} positions: max KL(T=1) {s['kl'][:, 0].max():.2e}, "
              f"top-1 agreement {s['top1_agree'].mean():.3f}, max |H_e - H_l| {np.abs(s['H_e'] - s['H_l']).max():.1e}")
        assert s["kl"][:, 0].max() <= 1e-6 and s["top1_agree"].min() == 1


def test_temperature(model, seqs):
    for ids, start in seqs:
        s = ek.sequence_stats(model, sharpened(model, 0.5), ids, start)
        mean_kl = s["kl"].mean(0)
        t_star = ek.TEMPS[int(mean_kl.argmin())]
        print(f"z/0.5, {len(s['H_e'])} positions: mean KL by T {dict(zip(ek.TEMPS, mean_kl.round(4)))}")
        print(f"  T* {t_star}, KL(T*) {mean_kl.min():.2e}, median slope {np.median(s['slope']):.4f}, "
              f"median R2 {np.median(s['r2']):.6f}, later entropy lower at {(s['H_l'] < s['H_e']).mean():.3f}")
        assert t_star == 0.5 and mean_kl.min() <= 1e-5
        assert abs(np.median(s["slope"]) - 2) < 1e-3 and np.median(s["r2"]) > 1 - 1e-5


def test_olmo_tagging():
    """One real DPO trace with the Olmo tokenizer: tag counts and the token the answer position predicts."""
    tok = AutoTokenizer.from_pretrained(OLMO)
    df = pd.read_csv(HERE / "results/olmo32b-popqa-think-dpo/phases.csv", dtype={"reasoning": str, "generated_text": str})
    r = next(df[df.phase == 2].fillna({"reasoning": "", "generated_text": ""}).itertuples())
    ids, pe, trace, ans = trace_positions(tok, render(tok, r.prompt, "native", False), r)
    tags = ek.pos_tags(len(ids) - 1 - pe, len(trace) + 1, ans - pe)
    by = lambda tag: [tok.decode([ids[pe + 1 + t]]) for t, g in enumerate(tags) if g == tag]
    print(f"Olmo DPO item {r.question_index}: {len(ids)} tokens, prompt {pe + 1}, generated {len(tags)}; "
          f"tags {pd.Series(tags).value_counts().to_dict()}")
    print(f"  q5 tail predicts {by('q5')[-4:]}, post predicts {by('post')}, answer predicts {by('answer')}, "
          f"generated_text {r.generated_text!r}, rendered prompt ends {render(tok, r.prompt, 'native', False)[-30:]!r}")
    assert by("answer") and by("answer")[0].strip() == r.generated_text.strip()[0]


def test_tokenizers_identical():
    ek.assert_same_tokenizers([m for m, _ in ek.CHECKPOINTS.values()])


def token_totals():
    """Cost input: prompt + continuation tokens per pair over the 300 eval items x 2 sources, each source rendered with
    its own checkpoint's template (load_traces checks that against the harness run's rendered_example)."""
    items = json.loads((HERE / "results" / ek.EVAL_ITEMS).read_text())["question_index"]
    per = {}
    for c, (model, tag) in ek.CHECKPOINTS.items():
        tok = AutoTokenizer.from_pretrained(model)
        texts = [(render(tok, r.prompt, "native", False), r) for r in
                 ek.load_traces(HERE / "results", tag, items, 300, tok).itertuples()]
        lens = [len(trace_positions(tok, t, r)[0]) for t, r in texts]
        per[c] = (sum(lens), max(lens))
        print(f"  {c}: {per[c][0]} tokens over {len(lens)} items, longest {per[c][1]}, "
              f"system prompt {sorted({ek.template_version(t) for t, _ in texts})}")
    for p in ek.PAIRS:
        a, b = p.split("-")
        print(f"  pair {p}: {per[a][0] + per[b][0]} tokens per model")


if __name__ == "__main__":
    model, tok = load_model(MODEL, "cpu")
    text = render(tok, "Which city is the capital of Australia? Answer briefly.", "on", False)
    seqs = [(tok(text + c).input_ids, len(tok(text).input_ids) - 1) for c in
            ("<think>\nThe capital is Canberra, not Sydney.\n</think>\n\nCanberra", "Canberra.")]
    test_hidden_path(model, seqs[0][0])
    test_self(model, seqs)
    test_temperature(model, seqs)
    print("run_pair on 2 real DPO / RL750 traces, Qwen as both models:")
    df = ek.run_pair(model, model, {"dpo": tok, "rl750": tok}, HERE / "results", "dpo-rl750", 1, check_render=False)
    print(df.groupby(["source", "pos_tag"]).size().to_dict(), f"max KL(T=1) {df['kl_T1.0'].max():.2e}")
    assert df["kl_T1.0"].max() <= 1e-6
    test_olmo_tagging()
    print("token totals (Olmo tokenizer):")
    token_totals()
    test_tokenizers_identical()
    print("all checks passed")
