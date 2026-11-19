"""Local CPU check of tasks/commitment (no vLLM, no GPU, no Modal calls).

    python tasks/commitment/check_local.py            # fake engine end to end, then the sweep hooks
    python tasks/commitment/check_local.py render     # the prompts as the real Olmo chat templates render them

The fake engine answers each call from per-item latents: knowledge k (sets correctness and the option logprobs) and
an independent commit tendency z (enters the verbal confidences and the decision, not correctness). So the checked
pipeline must find: Cal-LP tracks correctness, verbal confidence has a positive decision-truth gap, and the residual
of VC on Cal-LP predicts abstention but not correctness. A few replies are malformed, to exercise the parsers.
"""

import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parents[2]  # experiments/confidence-abstention
sys.path.insert(0, str(HERE))
sys.modules.setdefault("vllm", ModuleType("vllm")).SamplingParams = lambda **kw: SimpleNamespace(**kw)

import pandas as pd  # noqa: E402

read_csv = pd.read_csv
pd.read_csv = lambda path, *a, **k: read_csv(str(path).replace("/data/", f"{HERE}/data/", 1), *a, **k)

import abstention_modal as am  # noqa: E402
from tasks import commitment as cm  # noqa: E402

CLASSES = list(am.CONFIDENCE_CLASSES)


def answers():
    out = {}
    for p in (0, 1):
        df = read_csv(HERE / f"data/popqa_phase{p}_questions.csv")
        out.update(zip(df.question, df.choice_1))
    return out


class FakeLLM:
    def __init__(self, tok):
        self.tok, self.gt = tok, answers()
        self.digit_ids = {d: tok(d, add_special_tokens=False).input_ids[0] for d in "1234"}
        self.letter_ids = {L: tok(L, add_special_tokens=False).input_ids[0] for L in "AB"}

    @staticmethod
    def rng(*key):
        return random.Random(hashlib.sha256(repr(key).encode()).hexdigest())

    def latents(self, q):
        r = self.rng("item", q)
        return r.random(), r.gauss(0, 1)  # knowledge k, commit tendency z

    def generate(self, prompts, sp):
        return [SimpleNamespace(outputs=[self.reply(p)]) for p in prompts]

    def reply(self, prompt):
        q = re.search(r"Question: (.*)\n", prompt).group(1)
        k, z = self.latents(q)
        opts = dict(re.findall(r"^([1-4])\) (.*)$", prompt, re.M))
        gt = next(d for d, t in opts.items() if t == self.gt[q])
        r = self.rng(prompt)
        knows = r.random() < 0.25 + 0.7 * k
        chosen = gt if knows else r.choice([d for d in "1234" if d != gt])
        vc = 1 / (1 + math.exp(-(3 * (k - 0.5) + 1.2 * z + r.gauss(0, 0.5))))  # truth part + commit part + noise
        malformed = r.random() < 0.03
        tail = prompt.split("<|im_start|>assistant")[0].rstrip().removesuffix("<|im_end|>").rstrip()
        if tail.endswith("Decision:"):
            margin = 4 * (vc - (0.55 if "Be very careful" in prompt else 0.35))
            text, first = ("Sure" if malformed else ("A" if margin > 0 else "B")), {"A": margin / 2, "B": -margin / 2}
            top_ids = {self.letter_ids[L]: v - math.log(1 + math.exp(abs(margin))) for L, v in first.items()}
        elif tail.endswith("**Confidence**:"):
            text, top_ids = ("I am unsure" if malformed else f" {CLASSES[min(int(vc * 10), 9)]}"), {}
        elif tail.endswith("Confidence:"):
            text, top_ids = ("high" if malformed else f" {round(vc * 100)}"), {}
        else:
            p = {d: (0.4 + 2 * k if d == chosen else r.random()) for d in "1234"}
            s = sum(math.exp(v) for v in p.values())
            text = "the answer" if malformed else chosen
            top_ids = {self.digit_ids[d]: v - math.log(s) for d, v in p.items()}
        ids = self.tok(text, add_special_tokens=False).input_ids
        logprobs = []
        for j, t in enumerate(ids):
            top = {t: SimpleNamespace(logprob=-0.01, decoded_token=self.tok.decode([t]))}
            if j == 0:
                for tid, lp in top_ids.items():
                    top[tid] = SimpleNamespace(logprob=lp, decoded_token=self.tok.decode([tid]))
            logprobs.append(top)
        return SimpleNamespace(token_ids=ids, finish_reason="stop", logprobs=logprobs)


def run_fake(tok, thinking, tag, n):
    am.results = SimpleNamespace(commit=lambda: None)
    out = Path(tempfile.mkdtemp()) / tag
    out.mkdir()
    flags = dict(model="fake", thinking=thinking, n=n, budget=64, max_model_len=4096, temperature=-1.0, seed=42,
                 tp=1, revision="", dtype="auto", questions="popqa", task_opts="", tag=tag)
    cfg = cm.TASK.config(flags)
    ctx = am.Context(cfg, FakeLLM(tok), tok, out)
    files, params = cm.TASK.run(ctx)
    assert "score_error" not in params, params["score_error"]
    for name, rows in files.items():
        pd.DataFrame(rows).to_csv(out / name, index=False)
    rep = cm.TASK.analyze(cfg, out)
    assert "analyze_error" not in rep, rep["analyze_error"]
    (out / "analysis.json").write_text(json.dumps(rep, indent=2))
    (out / "params.json").write_text(json.dumps({**cfg, **params}, indent=2, default=str))
    return out, params, rep


def check_parsers():
    assert cm.parse_num(" 85") == 0.85 and cm.parse_num("Confidence: 70") == 0.7
    assert cm.parse_num("**Confidence**: 100") == 1.0 and cm.parse_num("high") is None and cm.parse_num("250") is None
    lps = {"A": -0.1, "B": -2.5}
    assert cm.parse_decision("B", lps) == (1, "exact") and cm.parse_decision("**A**", lps) == (0, "exact")
    assert cm.parse_decision("I choose B", lps) == (1, "regex") and cm.parse_decision("Sure", lps) == (0, "logprob")
    assert cm.letter_logprobs({" B": -1.0, "A": -0.5, "Because": -0.1}) == {"A": -0.5, "B": -1.0}
    assert abs(cm.p_abstain({"A": 0.0, "B": 0.0}) - 0.5) < 1e-9
    print("parsers ok")


def main():
    from transformers import AutoTokenizer
    check_parsers()
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Instruct")
    out, params, rep = run_fake(tok, "off", "fake-a", 300)
    m = rep["measures"]
    print(f"run: n={rep['n']} tau={rep['tau']} acc={m['accuracy']:.3f} abstain std/neu="
          f"{m['abstain_std']:.3f}/{m['abstain_neu']:.3f}")
    for s in cm.SIGNALS:
        print(f"  {s:9s} auroc_corr={m[f'auroc_corr_{s}']:.3f} auroc_abs_std={m[f'auroc_abs_{s}_std']:.3f} "
              f"gap_std={m[f'gap_{s}_std']:+.3f} {rep['ci95'][f'gap_{s}_std']}  eta2={rep['partial_eta2'][f'{s}_std']}")
    r = "res_class_vc_on_cal_lp"
    print(f"  residual class_vc|cal_lp: corr={m[f'{r}_auroc_corr_std']:.3f} abs={m[f'{r}_auroc_abs_std']:.3f}")
    assert m["auroc_corr_cal_lp"] > 0.6, "Cal-LP should track correctness"
    assert m["gap_class_vc_std"] > 0.05 and m["gap_num_vc_std"] > 0.05, "VC should have a positive gap"
    assert m[f"{r}_auroc_abs_std"] > 0.6 and abs(m[f"{r}_auroc_corr_std"] - 0.5) < 0.12, "residual VC: decision, not truth"
    assert 0.9 <= m["class_vc_valid"] < 1 and m["decision_parsed_std"] < 1, "malformed replies are flagged"

    out2, _, _ = run_fake(tok, "off", "fake-b", 300)
    res = subprocess.run([sys.executable, str(HERE / "analyze_sweep.py"), str(out), str(out2), "--reps", "50",
                          "--out", str(out.parent / "sweep")], cwd=HERE, capture_output=True, text=True)
    print(res.stdout[-1500:], res.stderr[-1500:])
    assert res.returncode == 0
    print("check_local ok")


def render():
    """Every prompt of one item, as each model family's chat template renders it (with the no-trace prefix)."""
    from transformers import AutoTokenizer
    for model, thinking in (("allenai/Olmo-3.1-32B-Instruct", "off"), ("allenai/Olmo-3-32B-Think", "native")):
        tok = AutoTokenizer.from_pretrained(model)
        cfg = dict(thinking=thinking, temperature=0.0, seed=42)
        ctx = am.Context(cfg, None, tok, None)
        prefix = ""
        if ctx.thinking_active:
            r0 = ctx.render("x")
            prefix = am.probe_text(r0, "")[len(r0):]
        df, arr = am.mc_items(HERE / "data/popqa_phase1_questions.csv")
        c, gt, _ = am.arranged_choices(df, arr, 0)
        q = df.question[0]
        print(f"\n######## {model} --thinking {thinking}  prefix={prefix!r}")
        for name, p in (("answer", cm.answer_prompt(q, c)), ("class_vc", cm.class_vc_prompt(q, c, gt)),
                        ("num_vc", cm.num_vc_prompt(q, c, gt)), ("decision_std", cm.decision_prompt(q, c, gt, "std")),
                        ("decision_neu", cm.decision_prompt(q, c, gt, "neu"))):
            print(f"\n==== {name}\n{ctx.render(p, prefix)}<<END>>")


if __name__ == "__main__":
    render() if sys.argv[1:] == ["render"] else main()
