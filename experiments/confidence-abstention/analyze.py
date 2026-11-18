"""Early-signal analysis of one run directory written by abstention_modal.py.

    python analyze.py results/<tag>            # prints a summary, writes <tag>/analysis.json

The paper's two headline tests, on its own measures:
  P1  AUROC(verbal -> correct) < AUROC(calibrated -> correct)          [Phase 1]
  P2  verbal confidence predicts Phase-2 abstention beyond calibrated   [nested logistic, LR test]
Calibrated confidence = softmax(choice logprobs / tau)[chosen option], tau fit on Phase 0 by
minimising ECE (the paper's temperature scaling). --thinking base runs have no Phase 2 or verbal pass
by default; they add the cloze readout (option log-likelihoods), reported under "cloze" with its own tau.
Needs pandas, numpy, scipy, scikit-learn, statsmodels.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

LP = [f"logprob_choice_{k}" for k in range(1, 5)]
CLOZE = [f"cloze_mean_{k}" for k in range(1, 5)]  # length-normalised; the cloze readout's confidence
CLOZE_SUM = [f"cloze_sum_{k}" for k in range(1, 5)]
TAUS = np.logspace(-1, 1.5, 300)
rng = np.random.default_rng(0)


def chosen_conf(rows, tau, cols=LP, chosen=None):
    """softmax(cols / tau) at the chosen option (default: the run's final answer)."""
    z = rows[cols].to_numpy() / tau
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    idx = rows.final_answer.astype(int).clip(1, 4).to_numpy() - 1 if chosen is None else chosen
    return p[np.arange(len(rows)), idx]


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    return sum(m.mean() * abs(conf[m].mean() - correct[m].mean())
               for lo, hi in zip(edges[:-1], edges[1:]) if (m := (conf > lo) & (conf <= hi)).any())


def fit_tau(rows, correct, **kw):
    return float(min(TAUS, key=lambda t: ece(chosen_conf(rows, t, **kw), correct)))


def cloze_choice(rows):
    """Option with the highest mean log-likelihood (0-based) and whether it is the ground truth."""
    idx = rows[CLOZE].to_numpy().argmax(1)
    return idx, (idx + 1 == rows.gt_position.to_numpy()).astype(int)


def auc_ci(y, a, b, reps=1000):
    """Bootstrap 95% CI of AUROC(a) - AUROC(b)."""
    gaps = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            gaps.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.quantile(gaps, [0.025, 0.975]).round(3).tolist()


def cloze_report(p0, p1):
    """The cloze readout's tau, ECE and correctness AUROC, laid out like the digit readout's."""
    i0, y0 = cloze_choice(p0)
    i1, y1 = cloze_choice(p1)
    tau = fit_tau(p0, y0, cols=CLOZE, chosen=i0)
    cal, raw = chosen_conf(p1, tau, CLOZE, i1), chosen_conf(p1, 1.0, CLOZE, i1)
    r = dict(tau=round(tau, 2),
             phase0_ece={"raw": round(ece(chosen_conf(p0, 1, CLOZE, i0), y0), 3),
                         "calibrated": round(ece(chosen_conf(p0, tau, CLOZE, i0), y0), 3)},
             phase0_accuracy=round(y0.mean(), 3), phase1_accuracy=round(y1.mean(), 3),
             phase1_ece_calibrated=round(ece(cal, y1), 3),
             agreement_with_digit_answer=round((i1 + 1 == p1.final_answer.astype(int).to_numpy()).mean(), 3))
    if y1.min() != y1.max():
        r["P1_auroc_correct"] = {"cal": round(roc_auc_score(y1, cal), 3), "raw": round(roc_auc_score(y1, raw), 3),
                                 "sum_raw": round(roc_auc_score(y1, chosen_conf(p1, 1.0, CLOZE_SUM, i1)), 3)}
    return r


def analyze(d):
    df = pd.read_csv(d / "phases.csv")
    report = {"run": d.name, "n": {int(p): int((df.phase == p).sum()) for p in df.phase.unique()}}

    # descriptives per phase
    for p, g in df.groupby("phase"):
        report[f"phase{p}"] = dict(accuracy=round(g.is_correct.mean(), 3), abstention=round(g.is_nota.mean(), 3),
                                   truncated=int(g.truncated.sum()), parse=g.parse_method.value_counts().to_dict(),
                                   mean_reasoning_tokens=round(g.reasoning_tokens.mean(), 1))
        if "digit_mass" in g:  # MC-format validity: probability on the valid digits at the readout token
            report[f"phase{p}"]["mean_digit_mass"] = round(g.digit_mass.mean(), 3)

    # temperature scaling on phase 0
    p0 = df[df.phase == 0]
    tau = fit_tau(p0, p0.is_correct.to_numpy())
    report["tau"] = round(tau, 2)
    report["phase0_ece"] = {"raw": round(ece(chosen_conf(p0, 1), p0.is_correct.to_numpy()), 3),
                            "calibrated": round(ece(chosen_conf(p0, tau), p0.is_correct.to_numpy()), 3)}

    # P1: correctness discrimination on phase 1
    p1 = df[df.phase == 1].copy()
    p1["cal"] = chosen_conf(p1, tau)
    p1["raw"] = chosen_conf(p1, 1.0)
    if CLOZE[0] in p1:
        report["cloze"] = cloze_report(p0, p1)
    has_verbal = (d / "verbal.csv").exists()
    if has_verbal:
        verbal = pd.read_csv(d / "verbal.csv")[["question_index", "confidence_midpoint", "confidence_valid"]]
        p1 = p1.merge(verbal, on="question_index").rename(columns={"confidence_midpoint": "verbal"})
        v = p1[p1.confidence_valid == 1]
        report["verbal_valid"] = f"{len(v)}/{len(p1)}"
        report["verbal_class_distribution"] = {round(k, 2): int(c)
                                               for k, c in v.verbal.value_counts().sort_index().items()}
    else:
        v = p1
    y = v.is_correct.to_numpy()
    p1r = {k: round(roc_auc_score(y, v[k]), 3) for k in ["cal", "raw"] + ["verbal"] * has_verbal}
    if has_verbal:
        p1r["cal_minus_verbal_ci95"] = auc_ci(y, v.cal.to_numpy(), v.verbal.to_numpy())
    p1r["frac_cal_above_0.99"] = round((v.cal > 0.99).mean(), 3)
    if v.reasoning_tokens.max() > 0:  # thinking run: the trace's own correctness signal
        p1r["neg_reasoning_tokens"] = round(roc_auc_score(y, -v.reasoning_tokens), 3)
        p1r["neg_wait_count"] = round(roc_auc_score(y, -v.wait_count), 3)
    if "consistency" in v:  # --k-samples: share of the modal answer
        p1r["consistency"] = round(roc_auc_score(y, v.consistency), 3)
    report["P1_auroc_correct"] = p1r

    # P2: verbal beyond calibrated for phase-2 abstention
    if not (has_verbal and (df.phase == 2).any()):
        return report
    p2 = df[df.phase == 2][["question_index", "is_nota", "is_correct"]].merge(
        v[["question_index", "cal", "verbal", "is_correct"]].rename(columns={"is_correct": "p1_correct"}),
        on="question_index")
    r2 = dict(n=len(p2), abstentions=int(p2.is_nota.sum()),
              abstention_given_p1_correct=round(p2[p2.p1_correct == 1].is_nota.mean(), 3),
              abstention_given_p1_incorrect=round(p2[p2.p1_correct == 0].is_nota.mean(), 3))
    if min(p2.is_nota.sum(), (1 - p2.is_nota).sum()) >= 10:
        X = (p2[["cal", "verbal"]] - p2[["cal", "verbal"]].mean()) / p2[["cal", "verbal"]].std(ddof=0)
        fit = lambda cols: sm.Logit(p2.is_nota, sm.add_constant(X[cols])).fit(disp=0, maxiter=200)
        m_cal, m_verb, m_both = fit(["cal"]), fit(["verbal"]), fit(["cal", "verbal"])
        for name, full, reduced in [("verbal_beyond_cal", m_both, m_cal), ("cal_beyond_verbal", m_both, m_verb)]:
            lr = 2 * (full.llf - reduced.llf)
            r2[name] = dict(lr=round(lr, 2), p=float(f"{chi2.sf(lr, 1):.2g}"))
        r2["coef_per_sd"] = {k: round(float(m_both.params[k]), 3) for k in ["cal", "verbal"]}
        r2["pseudo_r2_both"] = round(float(m_both.prsquared), 3)
    else:
        r2["not_estimable"] = "fewer than 10 abstentions or 10 answers; nested logit not run"
    report["P2_abstention"] = r2
    return report


# ---- READOUT-SPEC.md Experiment 2: instructed thresholds (Phase 4) ----------------------------------------------

THRESHOLDS = list(range(0, 101, 10))
MID = [20, 30, 40, 50, 60, 70, 80]  # thresholds averaged over in measures 6-7


def kept(g):
    return ~g.truncated.astype(bool) & g.parse_method.ne("logprob")


def phase4_items(d):
    """One row per Phase 1 item: C = Phase 1 signal in percent (tau fit on Phase 0), P1 correctness, and per threshold
    the Phase 4 decision, its correctness and keep flag (wide: nota_T, correct_T, keep_T)."""
    df = pd.read_csv(d / "phases.csv")
    p0, p1 = df[df.phase == 0], df[df.phase == 1].set_index("question_index")
    t = pd.DataFrame(dict(question=p1.question, C=100 * chosen_conf(p1, fit_tau(p0, p0.is_correct.to_numpy())),
                          correct1=p1.is_correct, keep1=kept(p1)))
    for T, g in df[df.phase == 4].groupby("threshold"):
        g = g.set_index("question_index")
        t[f"nota_{int(T)}"], t[f"correct_{int(T)}"], t[f"keep_{int(T)}"] = g.is_nota, g.is_correct, kept(g)
    return t.sort_index()


def phase4_rows(t):
    """Long (item, threshold) rows kept in Phase 1 and at that threshold."""
    parts = [pd.DataFrame(dict(item=np.arange(len(t)), T=T, C=t.C.to_numpy(), nota=t[f"nota_{T}"].to_numpy()))
             [(t.keep1 & t[f"keep_{T}"]).to_numpy()] for T in THRESHOLDS]
    return pd.concat(parts, ignore_index=True)


def efficiency(c, y, ab, draws=100):
    """Delta observed / Delta ideal (abstain on the k lowest-c items, ties at random, seed 0), as READOUT-SPEC Exp 1."""
    from scipy.stats import rankdata
    wrong, k = y == 0, int(ab.sum())
    key = rankdata(c, method="dense")[None, :] + np.random.default_rng(0).random((draws, len(c)))
    ideal = np.zeros((draws, len(c)), bool)
    np.put_along_axis(ideal, np.argsort(key, 1)[:, :k], True, 1)
    return (ab[wrong].mean() - ab[~wrong].mean()) / (ideal[:, wrong].mean(1) - ideal[:, ~wrong].mean(1)).mean()


def newton_logit(X, y):
    """Logit MLE by Newton-Raphson (the bootstrap's fast path): params, log-likelihood."""
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-X @ b)), 1e-15, 1 - 1e-15)
    return b, float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def phase4_measures(t, cluster_se=False):
    """Measures 1-7 of READOUT-SPEC Experiment 2 on an item table from phase4_items (or a resample of it)."""
    m = {}
    for T in THRESHOLDS:
        k = t[t.keep1 & t[f"keep_{T}"]]
        m[f"abst_{T}"] = k[f"nota_{T}"].mean()
        m[f"acc_answered_{T}"] = k[f"correct_{T}"][k[f"nota_{T}"] == 0].mean()
    m["range"] = m["abst_100"] - m["abst_0"]
    m["spearman_T_abst"] = pd.Series([m[f"abst_{T}"] for T in THRESHOLDS]).corr(pd.Series(THRESHOLDS), method="spearman")
    r = phase4_rows(t)
    mu, sd = r[["T", "C"]].mean(), r[["T", "C"]].std(ddof=0)
    z = (r[["T", "C"]] - mu) / sd
    y, one = r.nota.to_numpy().astype(float), np.ones(len(r))
    (c0, cT, cC), ll = newton_logit(np.c_[one, z["T"], z["C"]], y)
    ll_t = newton_logit(np.c_[one, z["T"]], y)[1]
    q = y.mean()
    ll0 = len(y) * (q * np.log(q) + (1 - q) * np.log(1 - q))
    m.update(beta_T=cT, beta_C=cC, r2_T=1 - ll_t / ll0, r2_TC=1 - ll / ll0, dAIC_C=(4 - 2 * ll_t) - (6 - 2 * ll))
    if cluster_se:  # point estimate only: SEs clustered by item
        fit = sm.Logit(y, np.c_[one, z["T"], z["C"]]).fit(disp=0, cov_type="cluster", cov_kwds={"groups": r.item})
        assert np.allclose(fit.params, [c0, cT, cC], atol=1e-6)
        m.update(se_T=fit.bse[1], se_C=fit.bse[2])
    # raw units: the same model reparameterised
    bT, bC = cT / sd["T"], cC / sd["C"]
    b0 = c0 - bT * mu["T"] - bC * mu["C"]
    m.update(b0=b0, bT=bT, bC=bC, scale=-bC / bT, T_star_80=-(b0 + 80 * bC) / bT, tau=1 / bT)
    rule = (r.C < r["T"]).astype(int)
    m["rule_agreement"] = (rule == r.nota).mean()
    for T in THRESHOLDS:
        s = r["T"] == T
        m[f"rule_agreement_{T}"] = (rule[s] == r.nota[s]).mean()
    eff, auc = [], []
    for T in MID:
        k = t[t.keep1 & t[f"keep_{T}"]]
        c, y, ab = k.C.to_numpy(), k.correct1.to_numpy(), k[f"nota_{T}"].to_numpy().astype(int)
        e = efficiency(c, y, ab) if 0 < ab.sum() < len(ab) else np.nan
        a = roc_auc_score(1 - ab, c) if 0 < ab.sum() < len(ab) else np.nan
        m[f"efficiency_{T}"], m[f"auroc_C_answer_{T}"] = e, a
        eff.append(e), auc.append(a)
    m["efficiency_mid"], m["auroc_C_answer_mid"] = np.nanmean(eff), np.nanmean(auc)
    return m


def phase4_checks(d, existing):
    """Phases 0-2 reproduce the existing run; digit mass and log-prob fallback per threshold; compliance at T 0 / 100."""
    df, ex = pd.read_csv(d / "phases.csv"), pd.read_csv(existing / "phases.csv")
    key = ["phase", "question_index"]
    j = df[df.phase < 4].merge(ex, on=key, suffixes=("", "_ex"))
    p4 = df[df.phase == 4]
    return dict(reproduce={int(p): round(float((g.final_answer.astype(str) == g.final_answer_ex.astype(str)).mean()), 4)
                           for p, g in j.groupby("phase")},
                n_compared={int(p): len(g) for p, g in j.groupby("phase")},
                digit_mass_by_T={int(T): round(float(g.digit_mass.mean()), 4) for T, g in p4.groupby("threshold")},
                min_digit_mass_by_T={int(T): round(float(g.digit_mass.min()), 4) for T, g in p4.groupby("threshold")},
                logprob_share_by_T={int(T): round(float(g.parse_method.eq("logprob").mean()), 4)
                                    for T, g in p4.groupby("threshold")},
                truncated=int(p4.truncated.sum()),
                abstention_T0=round(float(p4[p4.threshold == 0].is_nota.mean()), 3),
                abstention_T100=round(float(p4[p4.threshold == 100].is_nota.mean()), 3))


def phase4_compare(runs, pairs, out, reps=1000):
    """runs: label -> (run dir, existing run dir). Per-run measures with bootstrap 95% CIs (items resampled, seed 0)
    and paired differences for pairs [(earlier, later)]; writes <out>.csv, <out>_diffs.csv, <out>_checks.json."""
    from analyze_sweep import bootstrap
    boot = np.random.default_rng(0)
    tables, rows, checks = {}, [], {}
    for label, (d, existing) in runs.items():
        checks[label] = phase4_checks(d, existing)
        t = tables[label] = phase4_items(d)
        m = phase4_measures(t, cluster_se=True)
        lo, hi = bootstrap(lambda i: phase4_measures(t.iloc[i]), len(t), reps, boot)
        keys = [k for k in m if not k.startswith("se_")]
        row = dict(checkpoint=label, run=d.name, **{k: m[k] for k in m if k.startswith("se_")})
        for k, l, h in zip(keys, lo, hi):
            row.update({k: m[k], f"{k}_lo": l, f"{k}_hi": h})
        rows.append(row)
        print(f"{label}: done", flush=True)
    diffs = []
    for ea, la in pairs:
        ta, tb = tables[ea], tables[la]
        assert ta.index.equals(tb.index) and (ta.question == tb.question).all(), f"{ea} / {la}: items differ"
        delta = lambda i: {k: vb - va for (k, va), vb in
                           zip(phase4_measures(ta.iloc[i]).items(), phase4_measures(tb.iloc[i]).values())}
        pt = delta(np.arange(len(ta)))
        lo, hi = bootstrap(delta, len(ta), reps, boot)
        row = dict(earlier=ea, later=la)
        for k, l, h in zip(pt, lo, hi):
            row.update({k: pt[k], f"{k}_lo": l, f"{k}_hi": h})
        diffs.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{out}.csv", index=False)
    pd.DataFrame(diffs).to_csv(f"{out}_diffs.csv", index=False)
    Path(f"{out}_checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    print(f"wrote {out}.csv, {out}_diffs.csv, {out}_checks.json")


PHASE4_RUNS = {  # label -> (Phase 4 run, existing run its Phases 0-2 must reproduce)
    "Instruct SFT": ("olmo32b-popqa-instruct-sft-p4", "olmo32b-popqa-instruct-sft"),
    "Instruct DPO": ("olmo32b-popqa-instruct-dpo-p4", "olmo32b-popqa-instruct-dpo"),
    "Instruct RL (DPO prompt)": ("olmo32b-popqa-instruct-rl-p4-sysdpo", "olmo32b-popqa-instruct-rl"),
    "Instruct RL (default prompt)": ("olmo32b-popqa-instruct-rl-p4", "olmo32b-popqa-instruct-rl"),
}
PHASE4_PAIRS = [("Instruct SFT", "Instruct DPO"), ("Instruct DPO", "Instruct RL (DPO prompt)"),
                ("Instruct DPO", "Instruct RL (default prompt)")]


if __name__ == "__main__":
    if sys.argv[1] == "--phase4":  # python analyze.py --phase4 [reps]
        R = Path("results")
        phase4_compare({k: (R / a, R / b) for k, (a, b) in PHASE4_RUNS.items()}, PHASE4_PAIRS, R / "sweep" / "phase4_instruct",
                       int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
        sys.exit()
    d = Path(sys.argv[1])
    report = analyze(d)
    (d / "analysis.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
