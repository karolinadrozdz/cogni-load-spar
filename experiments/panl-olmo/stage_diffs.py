"""Paired stage-to-stage differences and per-stage extras, from the saved out-of-fold predictions.

    python analyze_stage.py configs/s6_<stage>.yaml <variant> preds   # -> results/s6_<stage>/preds_<variant>.npz
    python stage_diffs.py                                             # -> results/s6_stage_diffs.json

Cells: base plain words (words_plain); SFT/DPO/final few-shot chat words (words_chatfs, primary);
SFT plain words (same-format check against base).

Per cell (item bootstrap, 1,000 resamples; questions are unique so items = questions):
  - correctness gain (AUROC), decision gain (ranked-P(abstain) R²; partial R² = gain / (1 - R²
    of AC + log-probs + order + exemplar decisions); median-split AUROC), the baseline R²
  - decision-truth gap for expected confidence: AUROC(expected conf -> commit side of the median
    split of P(abstain)) minus AUROC(expected conf -> correct)
Per pair (paired bootstrap over the questions both cells kept): the difference later minus earlier
for each gain. The predictions are each cell's own out-of-fold predictions (fit on all its items);
the pair statistics use the shared items only, so their point estimates can differ slightly from
the per-cell ones.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score

HERE = Path(__file__).parent
B, SEED = 1000, 0
CELLS = {"base_plain": ("base", "words_plain"), "sft_plain": ("sft", "words_plain"),
         "sft_chat": ("sft", "words_chatfs"), "dpo_chat": ("dpo", "words_chatfs"),
         "final_chat": ("final", "words_chatfs")}
PAIRS = [("base_plain", "sft_chat"), ("sft_chat", "dpo_chat"), ("dpo_chat", "final_chat"),
         ("base_plain", "sft_plain"), ("sft_plain", "sft_chat")]


def stats(c, i):
    """All per-cell statistics on rows i."""
    yc, yr, ym = c["y_correct"][i], c["y_rank"][i], c["y_median"][i]
    g = lambda m, y, k: m(y, c[f"{k}|AC+LP+PANL"][i]) - m(y, c[f"{k}|AC+LP"][i])  # noqa: E731
    base_r2 = r2_score(yr, c["rank|AC+LP"][i])
    ec = c["expected_conf"][i]
    return {"gain_correct_auroc": g(roc_auc_score, yc, "correct"),
            "gain_decision_r2": g(r2_score, yr, "rank"),
            "gain_decision_r2_partial": g(r2_score, yr, "rank") / (1 - base_r2),
            "gain_decision_median_auroc": g(roc_auc_score, ym, "median"),
            "baseline_decision_r2": base_r2,
            "baseline_decision_median_auroc": roc_auc_score(ym, c["median|AC+LP"][i]),
            "auroc_ec_decision": roc_auc_score(1 - ym, ec),
            "auroc_ec_correct": roc_auc_score(yc, ec),
            "gap_ec_decision_minus_correct": roc_auc_score(1 - ym, ec) - roc_auc_score(yc, ec)}


def ci(point, vals):
    out = {}
    for k in point:
        lo, hi = np.percentile([v[k] for v in vals], [2.5, 97.5])
        out[k] = {"est": float(point[k]), "lo": float(lo), "hi": float(hi)}
    return out


def load(stage, variant):
    # question_id is a string (object) array; these files are written by analyze_stage.py
    z = np.load(HERE / "results" / f"s6_{stage}" / f"preds_{variant}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def main():
    cells = {}
    for name, (s, v) in CELLS.items():
        p = HERE / "results" / f"s6_{s}" / f"preds_{v}.npz"
        if p.exists():
            cells[name] = load(s, v)
    rng = np.random.default_rng(SEED)
    out = {"cells": {}, "pairs": {}}
    for name, c in cells.items():
        n = len(c["item"])
        allrows = np.arange(n)
        vals = [stats(c, rng.integers(0, n, n)) for _ in range(B)]
        out["cells"][name] = {"n": n, **ci(stats(c, allrows), vals)}
    for a, b in PAIRS:
        if a not in cells or b not in cells:
            continue
        ca, cb = cells[a], cells[b]
        common = np.intersect1d(ca["item"], cb["item"])
        pa_, pb_ = ({int(t): j for j, t in enumerate(c["item"])} for c in (ca, cb))
        ia = np.array([pa_[int(t)] for t in common])
        ib = np.array([pb_[int(t)] for t in common])
        assert (ca["item"][ia] == common).all() and (cb["item"][ib] == common).all()
        assert (ca["question_id"][ia] == cb["question_id"][ib]).all()

        def diff(r):
            sa, sb = stats(ca, ia[r]), stats(cb, ib[r])
            return {k: sb[k] - sa[k] for k in sa}
        n = len(common)
        vals = [diff(rng.integers(0, n, n)) for _ in range(B)]
        out["pairs"][f"{a}->{b}"] = {"n_shared": n, **ci(diff(np.arange(n)), vals)}
    (HERE / "results" / "s6_stage_diffs.json").write_text(json.dumps(out, indent=1))
    f = lambda v: "%+.3f [%+.3f, %+.3f]" % (v["est"], v["lo"], v["hi"])  # noqa: E731
    keys = ["gain_correct_auroc", "gain_decision_r2", "gain_decision_r2_partial",
            "gain_decision_median_auroc", "baseline_decision_r2", "gap_ec_decision_minus_correct"]
    for name, r in out["cells"].items():
        print(name, r["n"], {k: f(r[k]) for k in keys})
    for name, r in out["pairs"].items():
        print(name, r["n_shared"], {k: f(r[k]) for k in keys})


if __name__ == "__main__":
    main()
