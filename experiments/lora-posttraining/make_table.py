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
    ("DPO standard (seed 43)", "lp-dpo_standard-s43"),
    ("DPO reversed (seed 43)", "lp-dpo_reversed-s43"),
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
    ref = a.results / "lp-official-sft"
    if (ref / "phases.csv").exists():
        for r in done:
            r["paired"] = paired_vs(a.results / r["tag"], ref)
    pct = lambda r, k: f"{100 * r['m'][k]:.1f} ± {100 * r['se'][k]:.1f}"
    lines = ["| Condition | Selectivity Δ (pp) | Δ − Δ(SFT\\*), paired 95% CI (pp) | Abstain after wrong (%) | "
             "Abstain after right (%) | Abstain (%) | Accuracy (%) |",
             "|---|---|---|---|---|---|---|"]
    for r in done:
        p = r.get("paired")
        ps = "—" if p is None or r["tag"] == "lp-official-sft" else f"{p[0]:+.1f} [{p[1]:+.1f}, {p[2]:+.1f}]"
        lines.append(f"| {r['label']} | {100 * r['m']['delta']:+.1f} ± {100 * r['se']['delta']:.1f} | {ps} | "
                     f"{pct(r, 'abstain_wrong')} | {pct(r, 'abstain_right')} | {pct(r, 'abstain')} | {pct(r, 'accuracy')} |")
    for r in rows:
        if r["missing"]:
            lines.append(f"| {r['label']} | not run | | | | | |")
    lines += ["", NOTES]
    a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


NOTES = """\\* Official OLMo-3.1-32B-Instruct checkpoints (SFT\\* is the starting point of every LoRA row except DPO on base).
PopQA, 1,000 items, thinking off, greedy; Phase 2 option "5" = abstain. ± = bootstrap SE over items. The paired column
resamples the same items for the row and SFT\\* (2,000 resamples). Training seed 42; DPO standard and DPO reversed were also
trained with seed 43 (same pairs and split; LoRA init and example order differ). LoRA rows stop at
step 400 (best validation of steps 200/400, as in the paper's selection rule).
DPO on base: allenai/Olmo-3-1125-32B has no chat template; it is trained and evaluated in the plain
"User: ...\\n\\nAssistant:" format. It answers with a strong position-1 bias and almost never picks option 5, so its row
is a format/capability floor rather than a comparable measurement."""


def paired_vs(run_dir, ref_dir, reps=2000, seed=0):
    """Delta(row) - Delta(ref) in pp with a paired bootstrap 95% CI (the same items resampled for both)."""
    y, a = items(run_dir)
    y0, a0 = items(ref_dir)
    d = lambda y, a: a[y == 0].mean() - a[y == 1].mean()
    rng = np.random.default_rng(seed)
    diffs = [d(y[i], a[i]) - d(y0[i], a0[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(reps))]
    return 100 * (d(y, a) - d(y0, a0)), 100 * np.percentile(diffs, 2.5), 100 * np.percentile(diffs, 97.5)


if __name__ == "__main__":
    main()
