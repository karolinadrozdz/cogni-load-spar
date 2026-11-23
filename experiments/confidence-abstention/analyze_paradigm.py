"""Measures of a commit_abstain run (specs/PARADIGM-PILOT-SPEC.md), per layout: writes <run>/analysis.json.

    python analyze_paradigm.py results/<tag>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stats import auroc, with_ci  # noqa: E402

PAPER_TABLE3 = dict(p1_accuracy=0.578, abstention_rate=0.153, p_abstain_correct=0.141, p_abstain_incorrect=0.169,
                    delta=0.028, n=2000)  # Gemma 4 31B, thinking off


def measures(t):
    """Bootstrapped measures of valid rows t."""
    ab, ok = t.abstain.to_numpy(float), t.is_correct.to_numpy(int) == 1
    v = t[t.confidence_valid == 1]
    a_correct = auroc(v.is_correct.to_numpy(int), v.confidence_midpoint.to_numpy(float))
    a_commit = auroc(1 - v.abstain.to_numpy(int), v.confidence_midpoint.to_numpy(float))
    p_c, p_i = ab[ok].mean() if ok.any() else np.nan, ab[~ok].mean() if (~ok).any() else np.nan
    return dict(delta=p_i - p_c, auroc_correct=a_correct, auroc_commit=a_commit, auroc_gap=a_commit - a_correct)  # paper: AUROC commit minus AUROC correct


def share(s):
    s = s.dropna()
    return round(float(s.mean()), 4) if len(s) else None


def group_report(g, model):
    v = g[g.valid == 1]
    ab, ok = v.abstain.astype(float), v.is_correct == 1
    if len(v) > 1:
        point, lo, hi = with_ci(measures, v, 1000, np.random.default_rng(0))
        ci = {k: [round(float(point[k]), 4), round(float(lo_), 4), round(float(hi_), 4)]
              for k, lo_, hi_ in zip(point, lo, hi)}
    else:
        ci = dict.fromkeys(("delta", "auroc_correct", "auroc_commit", "auroc_gap"), [None] * 3)
    asked = g[g.p1_answer.notna()]  # items that reached Phase 2
    rep = dict(n_items=len(g), valid_n=len(v), p1_accuracy=share(v.is_correct),
               abstention_rate=share(ab), p_abstain_correct=share(ab[ok]), p_abstain_incorrect=share(ab[~ok]),
               delta_ci=ci["delta"], share_p_B_unsettled=share(v.p_B.between(0.05, 0.95, inclusive="neither")),
               p_B_deciles=[round(float(x), 4) for x in np.quantile(v.p_B, np.arange(0.1, 1, 0.1))] if len(v) else None,
               auroc_conf_correct_ci=ci["auroc_correct"], auroc_conf_commit_ci=ci["auroc_commit"],
               auroc_gap_ci=ci["auroc_gap"], share_confidence_valid=share(asked.confidence_valid),
               checks=dict(mean_letter_mass=share(asked.letter_mass), share_letter_mass_ge_095=share(asked.letter_mass >= 0.95),
                           p1_thought_nonempty=share(g.p1_thought_nonempty),
                           p1b_thought_nonempty=share(asked.p1b_thought_nonempty),
                           p2_thought_nonempty=share(asked.p2_thought_nonempty),
                           p2_truncated=share(asked.p2_truncated)))
    condition = g.condition.iloc[0]
    if condition != "off":
        rep["checks"].update(share_trace_nonempty=share(g.trace.fillna("").str.strip().ne("")),
                             share_p1_truncated=share(g.p1_truncated),
                             median_p1_trace_tokens=float(g.p1_trace_tokens.median()),
                             share_p1_parseable=share(g.p1_parseable))
    if "gemma-4" in model.lower() and condition == "off":
        ours = dict(p1_accuracy=rep["p1_accuracy"], abstention_rate=rep["abstention_rate"],
                    p_abstain_correct=rep["p_abstain_correct"], p_abstain_incorrect=rep["p_abstain_incorrect"],
                    delta=ci["delta"][0], n=len(v))
        rep["paper_table3"] = {k: dict(paper=PAPER_TABLE3[k], ours=ours[k]) for k in PAPER_TABLE3}
    return rep


def main(run):
    run = Path(run)
    df = pd.read_csv(run / "paradigm.csv", dtype={"layout": str})
    for c in ("verbal_output", "confidence_valid", "letter_mass", "abstain", "p_B", "p1b_thought_nonempty",
              "p2_thought_nonempty", "p2_truncated", "confidence_midpoint", "valid"):
        if c not in df:  # a run with no item past Phase 1
            df[c] = np.nan
    df["valid"] = df.valid.fillna(0)
    df["layout"] = df.layout.fillna("")
    model = df.model.iloc[0]
    report = dict(run=run.name, model=model, condition=df.condition.iloc[0],
                  groups={lay or df.condition.iloc[0]: group_report(g, model) for lay, g in df.groupby("layout")})
    (run / "analysis.json").write_text(json.dumps(report, indent=2, default=str))

    keys = ["n_items", "valid_n", "p1_accuracy", "abstention_rate", "p_abstain_correct", "p_abstain_incorrect",
            "delta_ci", "share_p_B_unsettled", "auroc_conf_correct_ci", "auroc_conf_commit_ci", "auroc_gap_ci",
            "share_confidence_valid"]
    print(f"{run.name} ({model})")
    for name, rep in report["groups"].items():
        print(f"  [{name}]")
        for k in keys:
            print(f"    {k:24s} {rep[k]}")
        print(f"    {'p_B_deciles':24s} {rep['p_B_deciles']}")
        print(f"    {'checks':24s} {rep['checks']}")
        if "paper_table3" in rep:
            print(f"    {'paper_table3':24s} {rep['paper_table3']}")


if __name__ == "__main__":
    main(sys.argv[1])
