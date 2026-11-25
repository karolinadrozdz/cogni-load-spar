"""Table 3 of Macar et al. (2026) with our abstention measures: one row per condition, from Artemis's
confidence_abstention runs (PopQA, thinking off, Phase 2 option "5" = none of these).

    python make_table.py --results ../confidence-abstention/results --out table3_abstention.md

Columns: Phase 1 accuracy; abstention rate overall, after a wrong answer and after a right answer; selectivity
Delta = P(abstain | wrong) - P(abstain | right). +- is the bootstrap standard error over items (2,000 resamples).
Rows are ordered by Delta, as the paper orders by TPR - FPR. Rows marked * are official checkpoints.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = [  # condition label as in the paper, run tag
    ("Margin + KL", "lp-margin_kl"),
    ("DPO standard", "lp-dpo_standard"),
    ("DPO no-reference", "lp-dpo_no_ref"),
    ("DPO*", "lp-official-dpo"),
    ("DPO on base (no SFT)", "lp-dpo_on_base"),
    ("DPO shuffled", "lp-dpo_shuffled"),
    ("SFT*", "lp-official-sft"),
    ("SFT on chosen", "lp-sft_chosen"),
    ("SFT on chosen + KL", "lp-sft_chosen_kl"),
    ("SFT on rejected", "lp-sft_rejected"),
    ("DPO reversed", "lp-dpo_reversed"),
]


def items(run_dir):
    d = pd.read_csv(run_dir / "phases.csv")
    p1 = d[d.phase == 1].set_index("question_index")
    p2 = d[d.phase == 2].set_index("question_index")
    return p1.is_correct.to_numpy(float), p2.is_nota.reindex(p1.index).to_numpy(float)


def measures(y, a):
    w, r = a[y == 0], a[y == 1]
    return dict(accuracy=y.mean(), abstain=a.mean(), abstain_wrong=w.mean(), abstain_right=r.mean(),
                delta=w.mean() - r.mean())


def row(run_dir, reps=2000, seed=0):
    y, a = items(run_dir)
    m = measures(y, a)
    rng = np.random.default_rng(seed)
    boot = [measures(y[ix], a[ix]) for ix in (rng.integers(0, len(y), len(y)) for _ in range(reps))]
    se = {k: float(np.std([b[k] for b in boot], ddof=1)) for k in m}
    return m, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).parent / "../confidence-abstention/results")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "table3_abstention.md")
    a = ap.parse_args()
    rows = []
    for label, tag in ROWS:
        d = a.results / tag
        if not (d / "phases.csv").exists():
            rows.append(dict(label=label, tag=tag, missing=True))
            continue
        m, se = row(d)
        rows.append(dict(label=label, tag=tag, missing=False, m=m, se=se))
    done = sorted([r for r in rows if not r["missing"]], key=lambda r: -r["m"]["delta"])
    pct = lambda r, k: f"{100 * r['m'][k]:.1f} ± {100 * r['se'][k]:.1f}"
    lines = ["| Condition | Selectivity Δ (pp) | Abstain after wrong (%) | Abstain after right (%) | Abstain (%) | Accuracy (%) |",
             "|---|---|---|---|---|---|"]
    for r in done:
        lines.append(f"| {r['label']} | {100 * r['m']['delta']:+.1f} ± {100 * r['se']['delta']:.1f} | "
                     f"{pct(r, 'abstain_wrong')} | {pct(r, 'abstain_right')} | {pct(r, 'abstain')} | {pct(r, 'accuracy')} |")
    for r in rows:
        if r["missing"]:
            lines.append(f"| {r['label']} | not run | | | | |")
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
