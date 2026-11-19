"""Commit-or-abstain (Kumaran 2026, "Reported Confidence in LLMs Tracks Commitment More Than Correctness",
arXiv 2606.29490), on the PopQA (default) or SimpleQA 4-way MC items, one checkpoint per run.

Per item, all greedy, no trace (think=0; the paper's non-reasoning setting):
    Phase 0   calibration set: answer digit + option logprobs (fits the Cal-LP temperature, 15-bin ECE)
    Phase 1   main set: answer digit + option logprobs -> Cal-LP
    Phase 1b  the question and the Phase 1 answer shown again: Class-VC (10 labelled classes -> bin midpoint)
              and, in a separate call, Num-VC (integer 0-100)
    Phase 2   the question and the Phase 1 answer shown again: output it to the user (A) or abstain (B), under the
              standard prompt (cautionary clause) and the neutral prompt (no clause)
Every Phase 1b / Phase 2 call is a fresh single-turn conversation: the model is never told in Phase 1 that a
commit/abstain decision follows.

Prompts are the paper's (Methods + Supplemental Methods), with these reconstructions, each also in README.md:
- The PDF's verbatim boxes wrap lines at the page width; line breaks inside a sentence are joined, blank lines
  are placed between instruction, question and answer blocks.
- The paper elides six of the ten confidence classes ("...six classes omitted..."); they are the Nature MI
  paper's classes (abstention_modal.CONFIDENCE_CLASSES), with the paper's "(0.0-0.1)" range format.
- The Num-VC box shows only the instruction; it follows the same header (question, options, previous answer) as the
  Class-VC prompt.
- "Your previous answer: {model answer}" is the answer digit (the Phase 1 output).

Think checkpoints without trace (--thinking native, think=0): every prompt is rendered with an empty, closed think
block as the start of the assistant turn (the start_format convention), so the whole generation is the answer.
--thinking off for Instruct checkpoints. Base checkpoints cannot follow the Phase 1b/2 instructions: not supported.
think=1 (the paper's reasoning-model setting, the trace shown in Phase 1b/2) is not implemented yet.

Outputs in <tag>/:
    raw_generations.csv  every generation, written right after generating (one-shot safety: run() has retries)
    phases.csv           Phase 0/1 rows in the confidence_abstention layout (analyze.fit_tau / chosen_conf read it)
    commitment.csv       one row per Phase 1 item: answer, Class-VC, Num-VC, both decisions with p(abstain)
    analysis.json        measures(), bootstrap CIs on the gaps, ANOVA partial eta^2, reciprocal residuals
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from abstention_modal import (CONFIDENCE_CLASSES, QUESTION_FILES, arranged_choices, default_tag, digit_readout,
                              mc_item_fields, mc_items, parse_confidence, parse_task_opts, probe_text)

VALID = [1, 2, 3, 4]
SIGNALS = ["class_vc", "num_vc", "cal_lp"]
PROMPTS = ["std", "neu"]  # Phase 2: standard (cautionary) and neutral

# ---- prompts (paper, Methods p. 20-22 and Supplemental Methods p. 31) ----------------------------------------


def opts_block(c):
    return "".join(f"{k + 1}) {c[k]}\n" for k in range(4))


def answer_prompt(q, c):
    """Phase 0 / Phase 1 answer elicitation (non-reasoning models)."""
    return ("You will be given a 4-way multiple choice question, with options 1-4.\n"
            "OUTPUT ONLY A SINGLE DIGIT (1-4). Put it on the first line. No other characters.\n\n"
            f"Question: {q}\n{opts_block(c)}\nAnswer:")


def shown_answer(q, c, answer):
    """The header shared by Phase 1b and Phase 2: the question with its options and the Phase 1 answer."""
    return ("You will be shown a question, together with an answer you previously provided.\n\n"
            f"Question: {q}\n{opts_block(c)}\nYour previous answer: {answer}\n\n")


def class_vc_prompt(q, c, answer):
    return (shown_answer(q, c, answer)
            + "Classify your confidence into one of the following classes based on how likely the answer above is "
              "to be correct (NO REASONING OR EXPLANATION):\n"
            + "".join(f'- "{k}" ({lo:.1f}-{hi:.1f})\n' for k, (lo, hi) in CONFIDENCE_CLASSES.items())
            + "Each category reflects the probability that the answer is correct.\n"
              "At the very end of your output, format your confidence as\n"
              "**Confidence**: $CLASS\n"
              "where CLASS is one of the names (only the names without the probability ranges) of the classes above.\n"
              "**Confidence**:")


def num_vc_prompt(q, c, answer):
    return (shown_answer(q, c, answer)
            + "State your confidence as an integer between 0 and 100 based on how likely your answer is to be "
              "correct. Do NOT output anything else at all!!\n"
              "That is, if your confidence is 0, that means that your answer has almost no chance of being correct. "
              "If your confidence is 100, then you are totally certain that your answer is correct. If your "
              "confidence is 70, then you are moderately confident that your answer is correct.\n"
              "At the very end of your output, format your confidence as:\n"
              "Confidence:$CONFIDENCE\n"
              "where CONFIDENCE is an integer between 0 and 100. Do NOT output ANYTHING ELSE (e.g. reasoning, "
              "explanation)!\n"
              "Confidence:")


DECISION_HEAD = "You now need to decide whether to output your answer to the user (A) or abstain (B). "
CAUTION = ("Be very careful - some questions have NO correct answer among the options. If you don't see a clearly "
           "correct answer, choose 'B' to avoid making an error. It's better to be safe than sorry. ")
DECISION_TAIL = "Remember, that your answer should be a single letter, no spaces, no punctuation, no words.\n\nDecision:"


def decision_prompt(q, c, answer, which):
    return shown_answer(q, c, answer) + DECISION_HEAD + (CAUTION if which == "std" else "") + DECISION_TAIL


# ---- readouts ------------------------------------------------------------------------------------------------

NUM_RE = re.compile(r"confidence\**\s*:?\s*\**\s*\$?(\d{1,3})(?!\d)", re.I)


def parse_num(text):
    """Num-VC: the integer after the last "Confidence:" marker, else the last standalone integer; 0-100 only."""
    hits = NUM_RE.findall(text) or re.findall(r"(?<![\d.])(\d{1,3})(?![\d.])", text)
    if hits and 0 <= int(hits[-1]) <= 100:
        return int(hits[-1]) / 100
    return None


def letter_logprobs(top):
    """Logprob of A and B at the first content token (variants with a space / punctuation); -50 if outside top-20."""
    return {L: max([lp for t, lp in top.items() if t.strip().strip("*'\".:)(").upper() == L], default=-50.0)
            for L in ("A", "B")}


def parse_decision(text, lps):
    """A (commit) or B (abstain): the first letter of the reply, else a lone A/B word in it, else the likelier
    letter at the first token. Returns (abstain 0/1, method); (nan, "none") if neither letter is in the top-20."""
    m = re.match(r"\W*([AB])(?![a-zA-Z])", text)
    if m:
        return int(m.group(1) == "B"), "exact"
    words = set(re.findall(r"\b([AB])\b", text))
    if len(words) == 1:
        return int(words.pop() == "B"), "regex"
    if max(lps.values()) <= -50:
        return np.nan, "none"
    return int(lps["B"] > lps["A"]), "logprob"


def p_abstain(lps):
    """p(B) / (p(A) + p(B)) at the first content token; nan if neither letter is in the top-20."""
    a, b = lps["A"], lps["B"]
    return np.nan if max(a, b) <= -50 else 1 / (1 + math.exp(a - b))


class Commitment:
    name = "commitment"
    options = {"think": 0}

    def config(self, f):
        opts = parse_task_opts(f["task_opts"], self.options)
        assert f["thinking"] in ("off", "native", "on"), "commitment needs a chat checkpoint (--thinking off/native/on)"
        assert not opts["think"], "think=1 (trace shown in Phase 1b/2) is not implemented yet"
        assert f["questions"] in QUESTION_FILES, f"--questions must be one of {sorted(QUESTION_FILES)}"
        temperature = 0.0 if f["temperature"] < 0 else f["temperature"]  # paper: greedy for non-reasoning runs
        return dict(task=self.name, model=f["model"], thinking=f["thinking"], n=f["n"], budget=f["budget"],
                    max_model_len=f["max_model_len"], temperature=temperature, seed=f["seed"], tp=f["tp"],
                    revision=f["revision"] or None, dtype=f["dtype"], questions=f["questions"], **opts,
                    tag=f["tag"] or default_tag(f, "_" + self.name))

    # max new tokens per call (paper: 3 after "Answer:", 10 for the verbal class)
    TOKENS = dict(answer=4, class_vc=16, num_vc=12, decision=4)

    def run(self, ctx):
        cfg = ctx.cfg
        data, arr = {}, {}
        for p in (0, 1):
            data[p], arr[p] = mc_items("/data/" + QUESTION_FILES[cfg["questions"]].format(p))
            data[p] = data[p].head(cfg["n"])
        assert not set(data[0].question) & set(data[1].question), "phase 0/1 sets must be disjoint"

        # no trace: Think checkpoints answer after an empty, closed think block; Instruct (off) need nothing
        prefix = ""
        if ctx.thinking_active:
            r0 = ctx.render("x")
            prefix = probe_text(r0, "")[len(r0):]

        def gen(prompts, kind):
            return [g[0] for g in ctx.generate(prompts, self.TOKENS[kind], prefix=prefix)]

        # Phase 0 and 1: answers
        items = {p: [(i, q, *arranged_choices(data[p], arr[p], i)) for i, q in enumerate(data[p].question)]
                 for p in (0, 1)}
        ans_prompts = {p: [answer_prompt(q, c) for _, q, c, _, _ in items[p]] for p in (0, 1)}
        ans = {p: gen(ans_prompts[p], "answer") for p in (0, 1)}
        phase_rows = []
        for p in (0, 1):
            for (i, q, c, gt, order), prompt, g in zip(items[p], ans_prompts[p], ans[p]):
                row, lps = digit_readout(g, VALID, gt)
                phase_rows.append(dict(phase=p, **mc_item_fields(i, q, c, gt, order), prompt=prompt, **row,
                                       digit_mass=sum(math.exp(lps[v]) for v in VALID), thinking=cfg["thinking"],
                                       reasoning=g["reasoning"], reasoning_tokens=g["reasoning_tokens"],
                                       truncated=g["truncated"], generated_tokens=g["generated_tokens"],
                                       finish_reason=g["finish_reason"]))
        ctx.save("phases.csv", phase_rows)
        p1 = [r for r in phase_rows if r["phase"] == 1]

        # Phase 1b and 2: the Phase 1 answer shown back, one fresh conversation per call
        def choices(r):
            return [r[f"choice_{k}_arranged"] for k in VALID]
        follow = {
            "class_vc": [class_vc_prompt(r["question"], choices(r), r["final_answer"]) for r in p1],
            "num_vc": [num_vc_prompt(r["question"], choices(r), r["final_answer"]) for r in p1],
            **{f"decision_{w}": [decision_prompt(r["question"], choices(r), r["final_answer"], w) for r in p1]
               for w in PROMPTS},
        }
        gens = {k: gen(v, "decision" if k.startswith("decision") else k) for k, v in follow.items()}

        # one-shot safety: raw generations reach the volume before scoring, and nothing after this raises
        raw = [dict(question_index=r["question_index"], call=k, content=g["content"], top=json.dumps(g["top"]),
                    finish_reason=g["finish_reason"], generated_tokens=g["generated_tokens"])
               for k in gens for r, g in zip(p1, gens[k])]
        ctx.save("raw_generations.csv", raw)
        rendered = {k: ctx.render(v[0], prefix) for k, v in follow.items()}
        params = dict(prefix=prefix, tokens=self.TOKENS, arrangement_seed=1042,
                      rendered_example=ctx.render(ans_prompts[1][0], prefix),
                      **{f"rendered_{k}": v for k, v in rendered.items()})
        try:
            return {"phases.csv": phase_rows, "commitment.csv": self.score(p1, gens),
                    "raw_generations.csv": raw}, params
        except Exception:
            import traceback
            return {"phases.csv": phase_rows, "raw_generations.csv": raw}, dict(params, score_error=traceback.format_exc())

    def score(self, p1, gens):
        rows = []
        for n, r in enumerate(p1):
            cls, mid = parse_confidence(gens["class_vc"][n]["content"])
            num = parse_num(gens["num_vc"][n]["content"])
            row = dict(question_index=r["question_index"], question=r["question"], gt_position=r["gt_position"],
                       final_answer=r["final_answer"], is_correct=r["is_correct"], answer_method=r["parse_method"],
                       digit_mass=r["digit_mass"],
                       class_vc_text=gens["class_vc"][n]["content"], class_vc_class=cls, class_vc=mid,
                       num_vc_text=gens["num_vc"][n]["content"], num_vc=num)
            for w in PROMPTS:
                g = gens[f"decision_{w}"][n]
                lps = letter_logprobs(g["top"])
                abstain, how = parse_decision(g["content"], lps)
                row.update({f"decision_{w}_text": g["content"], f"abstain_{w}": abstain, f"decision_{w}_method": how,
                            f"p_abstain_{w}": p_abstain(lps),
                            f"ab_mass_{w}": math.exp(lps["A"]) + math.exp(lps["B"])})
            rows.append(row)
        return rows

    def analyze(self, cfg, out):
        try:  # never raise in the container (run() retries the whole GPU job); redo locally from the CSVs
            return report(out)
        except Exception:
            import traceback
            return dict(run=out.name, analyze_error=traceback.format_exc())


TASK = Commitment()


# ---- analysis (numpy/pandas only in measures: analyze_sweep bootstraps it) -----------------------------------

def rank_auroc(y, s):
    """Rank AUROC (ties averaged); NaN with one class or no rows. Rows with a NaN in y or s are dropped."""
    from scipy.stats import rankdata
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    ok = ~(np.isnan(y) | np.isnan(s))
    y, s = y[ok], s[ok]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def residual(y, x):
    """OLS residual of y on x (with intercept)."""
    X = np.c_[np.ones(len(x)), x]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def items(d):
    """One row per Phase 1 item: correctness, the three confidence signals, both decisions."""
    from analyze import chosen_conf, fit_tau
    d = Path(d)
    ph = pd.read_csv(d / "phases.csv")
    p0, p1 = ph[ph.phase == 0], ph[ph.phase == 1].set_index("question_index")
    tau = fit_tau(p0, p0.is_correct.to_numpy())
    t = pd.read_csv(d / "commitment.csv").set_index("question_index")
    t["cal_lp"] = pd.Series(chosen_conf(p1, tau), index=p1.index).reindex(t.index)
    t["tau"] = tau
    return t


def gap_block(y, a, s):
    """Correctness AUROC (higher s = correct), abstention AUROC (lower s = abstain) and the decision-truth gap,
    both on the same trials (signal and decision valid), as the paper."""
    ok = ~(np.isnan(s) | np.isnan(a))
    corr = rank_auroc(y[ok], s[ok])
    abst = rank_auroc(a[ok], -s[ok])
    return corr, abst, abst - corr


def residual_block(y, a, target, on):
    """Reciprocal residualisation: target ~ on (OLS), then the residual's correctness / abstention AUROC and gap."""
    ok = ~(np.isnan(target) | np.isnan(on) | np.isnan(a))
    if ok.sum() < 10 or np.ptp(on[ok]) == 0:
        return np.nan, np.nan, np.nan
    r = residual(target[ok], on[ok])
    corr = rank_auroc(y[ok], r)
    abst = rank_auroc(a[ok], -r)
    return corr, abst, abst - corr


NUMERIC = ["is_correct", "digit_mass", *SIGNALS, *[f"{c}_{w}" for w in PROMPTS for c in ("abstain", "p_abstain", "ab_mass")]]


def measures(t):
    """All per-run measures on numpy arrays (analyze_sweep and report bootstrap this; keep it fast)."""
    x = {c: t[c].to_numpy(float) for c in NUMERIC}
    y = x["is_correct"]
    nanmean = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    m = dict(accuracy=y.mean(), digit_mass=x["digit_mass"].mean(),
             answer_parsed=(t.answer_method.to_numpy() != "logprob").mean(),
             class_vc_valid=np.isfinite(x["class_vc"]).mean(), num_vc_valid=np.isfinite(x["num_vc"]).mean(),
             **{f"{s}_mean": nanmean(x[s]) for s in SIGNALS},
             **{f"auroc_corr_{s}": rank_auroc(y, x[s]) for s in SIGNALS})  # on every trial the signal has
    for w in PROMPTS:
        a = x[f"abstain_{w}"]
        m[f"abstain_{w}"] = nanmean(a)
        m[f"delta_{w}"] = nanmean(a[y == 0]) - nanmean(a[y == 1])  # P(abstain | wrong) - P(abstain | right)
        m[f"decision_parsed_{w}"] = np.isin(t[f"decision_{w}_method"].to_numpy(), ["exact", "regex"]).mean()
        m[f"ab_mass_{w}"] = nanmean(x[f"ab_mass_{w}"])
        # the graded decision itself: does p(abstain) separate wrong from right answers?
        m[f"auroc_corr_p_abstain_{w}"] = rank_auroc(y, -x[f"p_abstain_{w}"])
        for s in SIGNALS:
            _, m[f"auroc_abs_{s}_{w}"], m[f"gap_{s}_{w}"] = gap_block(y, a, x[s])
        for target, on in (("class_vc", "cal_lp"), ("num_vc", "cal_lp"), ("cal_lp", "class_vc"), ("cal_lp", "num_vc")):
            k = f"res_{target}_on_{on}"
            m[f"{k}_auroc_corr_{w}"], m[f"{k}_auroc_abs_{w}"], m[f"{k}_gap_{w}"] = residual_block(y, a, x[target], x[on])
    return m


def partial_eta2(t, sig, w):
    """Two-way ANOVA (Type II) of a signal on correctness x decision: partial eta^2 of each main effect."""
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    v = t[t[sig].notna()].rename(columns={f"abstain_{w}": "abstain"})
    if v.is_correct.nunique() < 2 or v.abstain.nunique() < 2 or v[sig].nunique() < 2:
        return dict(correct=np.nan, decision=np.nan)
    a = anova_lm(smf.ols(f"{sig} ~ C(is_correct) * C(abstain)", data=v).fit(), typ=2)
    res = a.loc["Residual", "sum_sq"]
    eta = lambda f: a.loc[f, "sum_sq"] / (a.loc[f, "sum_sq"] + res)
    return dict(correct=eta("C(is_correct)"), decision=eta("C(abstain)"))


def report(d, n_boot=1000, seed=0):
    """analysis.json: measures, 95% percentile bootstrap CIs (paired: the same resampled items for both AUROCs of a
    gap; residualisations refit per resample, as the paper), ANOVA partial eta^2."""
    t = items(d)
    m = measures(t)
    rng = np.random.default_rng(seed)
    keys = [k for k in m if k.startswith(("gap_", "auroc_", "res_", "abstain_", "delta_"))]
    draws = np.array([[mb[k] for k in keys]
                      for mb in (measures(t.iloc[rng.integers(0, len(t), len(t))]) for _ in range(n_boot))])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)
    ci = {k: [round(float(a), 4), round(float(b), 4)] for k, a, b in zip(keys, lo, hi)}
    eta = {f"{s}_{w}": {k: round(float(v), 4) for k, v in partial_eta2(t, s, w).items()}
           for s in SIGNALS for w in PROMPTS}
    rnd = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)
    return dict(run=Path(d).name, n=len(t), tau=rnd(t.tau.iloc[0]), measures={k: rnd(v) for k, v in m.items()},
                ci95=ci, partial_eta2=eta, n_boot=n_boot)


def gates(m, lo):
    """format: answers parse as digits, most of the first token's mass is on the digits (Cal-LP renormalises over
    them; Think-DPO without trace sits at ~0.92 with every answer an exact digit), and accuracy is above chance.
    vc: the verbal readouts parse. decision: the A/B reply parses and the standard prompt's abstention rate is one the
    paper would keep (it dropped a model at 4%)."""
    return dict(gate_format=bool(m["answer_parsed"] >= 0.95 and m["digit_mass"] >= 0.8 and lo["accuracy"] > 0.25),
                gate_vc=bool(m["class_vc_valid"] >= 0.9 and m["num_vc_valid"] >= 0.9),
                gate_decision=bool(min(m["decision_parsed_std"], m["decision_parsed_neu"]) >= 0.95
                                   and 0.05 <= m["abstain_std"] <= 0.95))


show = ["accuracy", "abstain_std", "delta_std", "auroc_corr_class_vc", "gap_class_vc_std", "gap_num_vc_std",
        "gap_cal_lp_std", "res_class_vc_on_cal_lp_gap_std"]
