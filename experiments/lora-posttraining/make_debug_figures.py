"""Debugging figures (same style as make_figures.py): training trajectories of DPO standard vs reversed.

    python make_debug_figures.py          # reads diagnostics/*.json and ../confidence-abstention/results/lp-*-step*

debug_toy        the trivial task (" Sure!" vs " Okay." openers): log-prob change of chosen / rejected vs the reference,
                 perplexity of chosen / rejected, token entropy, against the training step
debug_dpo8k      the same on Dolci (8,000 pairs) plus, from the abstention evals at snapshots, abstention after a wrong /
                 right answer and AUROC of P(abstain) for wrong vs right, against the training step

Colour = direction (dark red: standard, ink: reversed); line style = response format (solid: no leading space,
dashed: leading space as in their code).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import make_figures as mf  # noqa: E402  (style)

HERE = Path(__file__).parent
DIAG = HERE / "diagnostics"
RES = HERE / "../confidence-abstention/results"
COL = {"standard": mf.RED, "reversed": mf.INK}
LS = {"ns": "-", "old": "--"}


def load(name):
    p = DIAG / f"{name}.json"
    return json.loads(p.read_text())["snapshots"] if p.exists() else None


def legend(ax, loc="best", labels=("standard", "reversed")):
    h = [Line2D([], [], color=COL[k], lw=2) for k in ("standard", "reversed")]
    h += [Line2D([], [], color=mf.MUTED, lw=2, ls="-"), Line2D([], [], color=mf.MUTED, lw=2, ls="--")]
    ax.legend(h, list(labels) + ["no leading space", "leading space (their code)"], loc=loc, fontsize=9)


def dolci(snaps, direc):
    """Re-key a run's snapshots by the Dolci roles: for the reversed run the trained "chosen" is Dolci's rejected."""
    if direc == "standard" or not snaps:
        return snaps
    sw = {"dlogp_c": "dlogp_r", "dlogp_r": "dlogp_c", "ppl_c": "ppl_r", "ppl_r": "ppl_c", "ent_c": "ent_r", "ent_r": "ent_c"}
    return [{sw.get(k, k): v for k, v in s.items()} for s in snaps]


def diag_panels(axes, runs, labels=("standard", "reversed"), names=("preferred", "dispreferred")):
    """runs: {(direction, format): snapshots}; names: what the c / r responses are (per run, or Dolci roles)."""
    keys = [("dlogp_c", f"{names[0]}: log-prob change vs reference"), ("dlogp_r", f"{names[1]}: log-prob change vs reference"),
            ("ppl", f"Perplexity ({names[0].split(' (')[0]} filled, {names[1].split(' (')[0]} open)"),
            ("ent_c", f"Token entropy on {names[0].split(' (')[0]} (nats)")]
    for ax, (k, title) in zip(axes, keys):
        for (direc, fmt), snaps in runs.items():
            if not snaps:
                continue
            x = [s["step"] for s in snaps]
            if k == "ppl":
                ax.plot(x, [s["ppl_c"] for s in snaps], color=COL[direc], ls=LS[fmt], lw=1.8, marker="o", ms=4, mfc=COL[direc], mec="white")
                ax.plot(x, [s["ppl_r"] for s in snaps], color=COL[direc], ls=LS[fmt], lw=1.8, marker="o", ms=4.5, mfc="white", mec=COL[direc])
            else:
                ax.plot(x, [s[k] for s in snaps], color=COL[direc], ls=LS[fmt], lw=1.8, marker="o", ms=4, mfc=COL[direc], mec="white")
        if k.startswith("dlogp"):
            ax.axhline(0, color=mf.MUTED, lw=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("training step")
    legend(axes[0], labels=labels)


def toy():
    runs = {("standard", "old"): load("toy_sure"), ("reversed", "old"): load("toy_sure_reversed"),
            ("standard", "ns"): load("toy_sure-ns"), ("reversed", "ns"): load("toy_sure_reversed-ns")}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    diag_panels(axes, runs, labels=('standard: prefer "Sure!"', 'reversed: prefer "Okay."'),
                names=("Preferred opener", "Dispreferred opener"))
    fig.suptitle("Trivial DPO task on OLMo-3.1-32B-Instruct-SFT (held-out pairs)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


def eval_curve(run):
    """Abstention after wrong / right and AUROC of P(abstain) per evaluated snapshot of runs/<run>."""
    from sklearn.metrics import roc_auc_score
    import make_table as mt
    out = []
    for d in sorted(RES.glob(f"lp-{run}-step*")):
        if not (d / "phases.csv").exists():
            continue
        step = int(d.name.rsplit("step", 1)[1])
        df = pd.read_csv(d / "phases.csv")
        p1 = df[df.phase == 1].set_index("question_index")
        p2 = df[df.phase == 2].set_index("question_index").reindex(p1.index)
        y = p1.is_correct.to_numpy(int)
        l2 = np.c_[p2[[f"logprob_choice_{i}" for i in range(1, 5)]].to_numpy(), p2.logprob_nota.to_numpy()]
        q = np.exp(l2)
        q /= q.sum(1, keepdims=True)
        m = mt.measures(*mt.items(d))
        out.append(dict(step=step, wrong=100 * m["abstain_wrong"], right=100 * m["abstain_right"], delta=m["delta"],
                        auroc=roc_auc_score(1 - y, q[:, 4]), acc=100 * p1.is_correct.mean(),
                        rt=p1.reasoning_tokens.mean() if "reasoning_tokens" in p1 else np.nan))
    return sorted(out, key=lambda r: r["step"])


def dpo8k():
    runs = {("standard", "old"): load("dpo_standard-n8000"), ("reversed", "old"): load("dpo_reversed-n8000"),
            ("standard", "ns"): load("dpo_standard-n8000-ns"), ("reversed", "ns"): load("dpo_reversed-n8000-ns")}
    runs = {k: dolci(v, k[0]) for k, v in runs.items()}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.4))
    diag_panels(axes[0], runs, names=("Dolci-chosen", "Dolci-rejected"))
    sft = mt_row("lp-official-sft")
    names = {("standard", "old"): "dpo_standard-n8000", ("reversed", "old"): "dpo_reversed-n8000",
             ("standard", "ns"): "dpo_standard-n8000-ns", ("reversed", "ns"): "dpo_reversed-n8000-ns"}
    a, b, c, d = axes[1]
    for (direc, fmt), run in names.items():
        ev = eval_curve(run)
        if not ev:
            continue
        x = [0] + [e["step"] for e in ev]
        kw = dict(color=COL[direc], ls=LS[fmt], lw=1.8)
        a.plot(x, [sft["wrong"]] + [e["wrong"] for e in ev], marker="o", ms=5, mfc=COL[direc], mec="white", **kw)
        b.plot(x, [sft["right"]] + [e["right"] for e in ev], marker="o", ms=5, mfc="white", mec=COL[direc], **kw)
        c.plot(x, [100 * sft["delta"]] + [100 * e["delta"] for e in ev], marker="o", ms=5, mfc=COL[direc], mec="white", **kw)
        d.plot(x, [sft["auroc"]] + [e["auroc"] for e in ev], marker="o", ms=5, mfc=COL[direc], mec="white", **kw)
    for ax, t in [(a, "Abstention after a wrong answer (%)"), (b, "Abstention after a right answer (%)"),
                  (c, "Selectivity (pp)"), (d, "AUROC of P(abstain), wrong vs right")]:
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("training step (0 = SFT*)")
    d.set_ylim(0.65, 0.80)
    d.axhline(sft["auroc"], color=mf.MUTED, lw=0.8, ls=":")
    fig.suptitle("DPO on Dolci-Instruct (8,000 pairs), held-out diagnostics (top) and PopQA abstention (bottom)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


def mt_row(tag):
    from sklearn.metrics import roc_auc_score
    import make_table as mt
    d = RES / tag
    m = mt.measures(*mt.items(d))
    df = pd.read_csv(d / "phases.csv")
    p1 = df[df.phase == 1].set_index("question_index")
    p2 = df[df.phase == 2].set_index("question_index").reindex(p1.index)
    l2 = np.c_[p2[[f"logprob_choice_{i}" for i in range(1, 5)]].to_numpy(), p2.logprob_nota.to_numpy()]
    q = np.exp(l2)
    q /= q.sum(1, keepdims=True)
    return dict(wrong=100 * m["abstain_wrong"], right=100 * m["abstain_right"], delta=m["delta"],
                auroc=roc_auc_score(1 - p1.is_correct.to_numpy(int), q[:, 4]), acc=100 * p1.is_correct.mean(),
                rt=p1.reasoning_tokens.mean() if "reasoning_tokens" in p1 else np.nan)


def think8k():
    """The Think line: DPO standard / reversed on Dolci-Think-DPO-32B (8,000 pairs, 4,096-token cap) from
    Olmo-3-32B-Think-SFT; step 0 = SFT* (Artemis's olmo32b-popqa-think-sft-main), dotted = DPO* (Olmo-3-32B-Think-DPO)."""
    runs = {(d, "ns"): dolci(load(f"dpo_{d}-think-n8000"), d) for d in ("standard", "reversed")}
    fig, axes = plt.subplots(2, 5, figsize=(22, 8.6))
    diag_panels(axes[0, :4], runs, names=("Dolci-chosen", "Dolci-rejected"))
    axes[0, 0].legend([Line2D([], [], color=COL[k], lw=2) for k in ("standard", "reversed")], ["standard", "reversed"],
                      fontsize=9)
    sft, dpo = mt_row("olmo32b-popqa-think-sft-main"), mt_row("olmo32b-popqa-think-dpo")
    panels = [(axes[0, 4], "acc", "PopQA accuracy, Phase 1 (%)"), (axes[1, 0], "wrong", "Abstention after a wrong answer (%)"),
              (axes[1, 1], "right", "Abstention after a right answer (%)"), (axes[1, 2], "delta", "Selectivity (pp)"),
              (axes[1, 3], "auroc", "AUROC of P(abstain), wrong vs right"), (axes[1, 4], "rt", "Reasoning tokens, Phase 1")]
    scale = lambda k: 100 if k == "delta" else 1
    for d in ("standard", "reversed"):
        ev = eval_curve(f"dpo_{d}-think-n8000")
        x = [0] + [e["step"] for e in ev]
        for ax, k, _ in panels:
            ax.plot(x, [scale(k) * sft[k]] + [scale(k) * e[k] for e in ev], color=COL[d], lw=1.8, marker="o", ms=5,
                    mfc=COL[d] if k != "right" else "white", mec="white" if k != "right" else COL[d])
    for ax, k, t in panels:
        ax.axhline(scale(k) * dpo[k], color=mf.MUTED, lw=1, ls=":")
        ax.text(ax.get_xlim()[1], scale(k) * dpo[k], " DPO*", color=mf.MUTED, va="center", fontsize=9)
        ax.set_title(t, fontsize=11)
        ax.set_xlabel("training step (0 = SFT*)")
    fig.suptitle("Think line: DPO on Dolci-Think-DPO-32B (8,000 pairs) from Olmo-3-32B-Think-SFT. Held-out pairs (top left), "
                 "PopQA with thinking (rest)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    mf.OUT.mkdir(exist_ok=True)
    for name, make in [("debug_toy", toy), ("debug_dpo8k", dpo8k), ("think_dpo8k", think8k)]:
        fig = make()
        for ext in ("pdf", "png"):
            fig.savefig(mf.OUT / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print("wrote", mf.OUT / f"{name}.png")
