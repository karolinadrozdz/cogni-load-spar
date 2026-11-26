"""Figures in the style of Artemis's OLMo Think-line figure (serif, dark red, filled = after a wrong answer, open =
after a right answer, grey gap between them, stage brackets under the axis).

    python make_figures.py                      # writes figures/*.pdf and figures/*.png

think_line   her figure rebuilt from her runs (olmo32b-popqa-think-*): abstention after wrong / right and selectivity
             across Think SFT 2k / 6k / final, DPO, RL steps 50 ... 2300 (750 = Olmo-3-32B-Think, 2300 = Olmo-3.1).
lora_table3  our Table 3 rows in the same two panels: abstention after wrong / right, and selectivity with 95% CIs.
lora_paired  per row, selectivity minus SFT*'s on the same items (paired bootstrap 95% CI); seed-43 reruns if present.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_table as mt  # noqa: E402

HERE = Path(__file__).parent
RES = HERE / "../confidence-abstention/results"
OUT = HERE / "figures"

RED = "#8b1a1a"
INK = "#222222"
MUTED = "#666666"
GAP = "#efefef"
GRID = "#dddddd"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 200,
})
SEL_LABEL = r"$P(\mathrm{abstain}\mid\mathrm{wrong}) - P(\mathrm{abstain}\mid\mathrm{right})$"


def bracket(ax, x0, x1, label, y=-0.30):
    """A stage bracket under the x axis, as in her figure: a line from x0 to x1 and a label below it."""
    tr = ax.get_xaxis_transform()
    ax.plot([x0, x1], [y, y], color=MUTED, lw=0.9, transform=tr, clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.04, label, ha="center", va="top", color=MUTED, transform=tr, fontsize=11)


def abstention_panel(ax, x, wrong, right, connect=True, ew=None, er=None, legend_loc="lower right"):
    ax.fill_between(x, right, wrong, color=GAP, lw=0, zorder=0) if connect else \
        ax.vlines(x, right, wrong, color=GAP, lw=10, zorder=0)
    ls_w, ls_r = ("-", "--") if connect else ("none", "none")
    ax.errorbar(x, wrong, yerr=ew, color=RED, ls=ls_w, lw=2, marker="o", ms=6.5, mfc=RED, mec="white", mew=1.2,
                elinewidth=1, capsize=0, label="After a wrong answer", zorder=3)
    ax.errorbar(x, right, yerr=er, color=RED, ls=ls_r, lw=2, marker="o", ms=7, mfc="white", mec=RED, mew=1.5,
                elinewidth=1, capsize=0, label="After a right answer", zorder=3)
    ax.set_ylabel("Abstention rate (%)")
    from matplotlib.lines import Line2D  # proxy handles: no error-bar ticks in the legend
    ls = ("-", "--") if connect else ("none", "none")
    ax.legend(handles=[Line2D([], [], color=RED, ls=ls[0], lw=2, marker="o", ms=6.5, mfc=RED, mec="white", mew=1.2),
                       Line2D([], [], color=RED, ls=ls[1], lw=2, marker="o", ms=7, mfc="white", mec=RED, mew=1.5)],
              labels=["After a wrong answer", "After a right answer"], loc=legend_loc)


# ---- 1. Artemis's Think line -------------------------------------------------------------------------------------
THINK = [("2k", "sft-1e-4-step2000"), ("6k", "sft-1e-4-step6000"), ("final", "sft-main"), ("DPO", "dpo"),
         ("50", "rl-step0050"), ("250", "rl-step0250"), ("500", "rl-step0500"), ("750", "rl-main"),
         ("1100", "rl31-step1100"), ("1500", "rl31-step1500"), ("1900", "rl31-step1900"), ("2300", "rl31-main")]


def think_line():
    ms = [mt.measures(*mt.items(RES / f"olmo32b-popqa-think-{t}")) for _, t in THINK]
    x = np.arange(len(THINK))
    wrong = np.array([100 * m["abstain_wrong"] for m in ms])
    right = np.array([100 * m["abstain_right"] for m in ms])
    sel = np.array([m["delta"] for m in ms])
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.2))
    abstention_panel(a, x, wrong, right)
    a.set_ylim(0, 100)
    a.set_title("Abstention rate")
    b.axvspan(3.5, len(x) - 0.5, color=GAP, lw=0, zorder=0)
    b.plot(x, sel, color=INK, lw=2, marker="o", ms=6.5, mfc=INK, mec="white", mew=1.2, zorder=3)
    rl = sel[4:]
    b.text((3.5 + len(x) - 0.5) / 2, 0.465, f"RL: flat at {rl.min():.2f} to {rl.max():.2f}", ha="center", color=MUTED)
    b.set_ylim(0, 0.5)
    b.set_ylabel(SEL_LABEL)
    b.set_title("Selectivity")
    for ax in (a, b):
        ax.set_xticks(x, [l for l, _ in THINK], rotation=45)
        ax.set_xlim(-0.5, len(x) - 0.5)
        bracket(ax, -0.3, 2.3, "Think SFT", y=-0.17)
        bracket(ax, 3.7, len(x) - 0.7, "Think RL (step)", y=-0.17)
    fig.subplots_adjust(bottom=0.22, wspace=0.18)
    return fig


# ---- 2. our Table 3 rows -----------------------------------------------------------------------------------------
LORA = [  # label, tag; grouped as in the brackets below
    ("SFT*", "lp-official-sft"), ("DPO*", "lp-official-dpo"),
    ("DPO standard", "lp-dpo_standard"), ("DPO shuffled", "lp-dpo_shuffled"), ("DPO reversed", "lp-dpo_reversed"),
    ("DPO no-reference", "lp-dpo_no_ref"), ("Margin + KL", "lp-margin_kl"),
    ("SFT on chosen", "lp-sft_chosen"), ("SFT on chosen + KL", "lp-sft_chosen_kl"), ("SFT on rejected", "lp-sft_rejected"),
    ("DPO on base", "lp-dpo_on_base"),
]
GROUPS = [(0, 1, "Official"), (2, 6, "DPO-type (LoRA)"), (7, 9, "SFT (LoRA)"), (10, 10, "no SFT")]
SEEDS = [43]


def seed_runs(tag):
    return [(s, RES / f"{tag}-s{s}") for s in SEEDS if (RES / f"{tag}-s{s}" / "phases.csv").exists()]


def lora_table3():
    rows = [mt.row(RES / t) for _, t in LORA]
    x = np.arange(len(LORA))
    m = lambda k: np.array([100 * r[0][k] for r in rows])
    se = lambda k: np.array([100 * 1.96 * r[1][k] for r in rows])
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.6))
    abstention_panel(a, x, m("abstain_wrong"), m("abstain_right"), connect=False, ew=se("abstain_wrong"),
                     er=se("abstain_right"), legend_loc="upper right")
    a.set_ylim(0, 50)
    a.set_title("Abstention rate (PopQA, thinking off)")
    sft = rows[0][0]["delta"]
    sel, ci = m("delta") / 100, se("delta") / 100
    b.axhline(sft, color=MUTED, lw=1, ls="--", zorder=1)
    b.text(len(x) - 0.45, sft + 0.006, "SFT*", color=MUTED, ha="right", va="bottom", fontsize=10)
    colors = [RED if t == "lp-official-dpo" else INK for _, t in LORA]
    for xi, s, c, col in zip(x, sel, ci, colors):
        b.errorbar(xi, s, yerr=c, color=col, marker="o", ms=7, mfc=col, mec="white", mew=1.2, elinewidth=1.2,
                   capsize=0, zorder=3)
    extra = False
    for i, (_, t) in enumerate(LORA):
        for s, d in seed_runs(t):
            mm = mt.measures(*mt.items(d))
            b.plot(i + 0.22, mm["delta"], marker="D", ms=6, mfc="white", mec=INK, mew=1.3, ls="none", zorder=3)
            extra = True
    if extra:
        b.plot([], [], marker="o", ms=7, color=INK, ls="none", label="seed 42, with 95% CI")
        b.plot([], [], marker="D", ms=6, mfc="white", mec=INK, ls="none", label="seed 43")
        b.legend(loc="upper right")
    b.set_ylim(-0.02, 0.3)
    b.set_ylabel(SEL_LABEL)
    b.set_title("Selectivity")
    for ax in (a, b):
        ax.set_xticks(x, [l for l, _ in LORA], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(x) - 0.4)
        for g0, g1, lab in GROUPS:
            bracket(ax, g0 - 0.35, g1 + 0.35, lab, y=-0.46)
    fig.subplots_adjust(bottom=0.36, wspace=0.18)
    return fig


def lora_paired():
    ref = RES / "lp-official-sft"
    items = [(l.replace("\n", " "), t) for l, t in LORA if t not in ("lp-official-sft", "lp-dpo_on_base")]
    est = [(l, t, mt.paired_vs(RES / t, ref)) for l, t in items]
    est.sort(key=lambda e: e[2][0])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.axvline(0, color=MUTED, lw=1)
    y = np.arange(len(est))
    for yi, (l, t, (d, lo, hi)) in zip(y, est):
        col = RED if t == "lp-official-dpo" else INK
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.5, zorder=2)
        ax.plot(d, yi, marker="o", ms=7.5, color=col, mec="white", mew=1.2, zorder=3)
        for s, dd in seed_runs(t):
            ax.plot(mt.paired_vs(dd, ref)[0], yi - 0.28, marker="D", ms=6, mfc="white", mec=col, mew=1.3, zorder=3)
    ax.set_yticks(y, [e[0] for e in est])
    ax.set_xlabel("Selectivity minus SFT*'s, same items (pp)")
    ax.set_title("Change in selectivity from SFT*  (paired bootstrap 95% CI)")
    if any(seed_runs(t) for _, t, _ in est):
        ax.plot([], [], marker="o", ms=7, color=INK, ls="none", label="seed 42")
        ax.plot([], [], marker="D", ms=6, mfc="white", mec=INK, ls="none", label="seed 43")
        ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, make in [("think_line", think_line), ("lora_table3", lora_table3), ("lora_paired", lora_paired)]:
        fig = make()
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{name}.png")
