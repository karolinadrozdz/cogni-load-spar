"""Cross-item PANL activation swap, from results/<run>/swap.json (no model needed).

    python analyze_swap.py configs/minimal.yaml   # -> results/<run>/swap_metrics.json, figure

Shift = recipient's expected confidence with the donor's PANL residual patched in, minus its
unpatched value; reported in SD units (SD of expected confidence over all clean items). The
opposite-tercile and same-tercile conditions share recipients, so their difference is paired.
Also reported: the fraction of the donor-recipient confidence gap that the patch transfers.
CIs: bootstrap over recipients (1,000 resamples).
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
B = 1000


def ci(x, seed=0):
    rng = np.random.default_rng(seed)
    v = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return {"est": float(x.mean()), "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5))}


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    res = HERE / "results" / cfg["run"]
    s = json.load(open(res / "swap.json"))
    sd, layers = s["sd_expected_conf"], s["layers"]
    rec_conf = {"low": np.array(s["base_low"]), "high": np.array(s["base_high"])}
    conds = {"high->low": "low", "low->low": "low", "self->low": "low",
             "low->high": "high", "high->high": "high", "self->high": "high"}
    sh = lambda c, layer: np.array(s["shifts"][f"{c}|{layer}"]) / sd  # noqa: E731
    m = {"sd_expected_conf": sd, "terciles": s["terciles"], "n_pairs": s["n_pairs"],
         "by_layer": {}, "paired": {}, "gap_transfer": {}}
    for c, rec in conds.items():
        gap = (np.array(s["donor_conf"][c]) - rec_conf[rec]) / sd
        m["by_layer"][c] = {layer: ci(sh(c, layer)) for layer in layers}
        m[f"mean_gap_sd_{c}"] = float(gap.mean())
        if c in ("high->low", "low->high"):  # same-tercile gaps are ~0, so no ratio there
            m["gap_transfer"][c] = {layer: float(sh(c, layer).mean() / gap.mean())
                                    for layer in layers}
    for swap, ctrl in (("high->low", "low->low"), ("low->high", "high->high")):
        m["paired"][f"{swap} minus {ctrl}"] = {
            layer: ci(sh(swap, layer) - sh(ctrl, layer)) for layer in layers}
    best = {k: max(layers, key=lambda layer: abs(v[layer]["est"]))
            for k, v in m["paired"].items()}
    m["peak"] = {k: {"layer": best[k], **m["paired"][k][best[k]]} for k in best}

    fig, ax = plt.subplots(figsize=(7, 4))
    style = {"high->low": ("C3", "-"), "low->low": ("C3", ":"), "self->low": ("C3", "--"),
             "low->high": ("C0", "-"), "high->high": ("C0", ":"), "self->high": ("C0", "--")}
    for c, (col, ls) in style.items():
        e = [m["by_layer"][c][layer] for layer in layers]
        ax.plot(layers, [x["est"] for x in e], color=col, ls=ls, label=c)
        ax.fill_between(layers, [x["lo"] for x in e], [x["hi"] for x in e], color=col, alpha=0.12)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("layer patched (PANL residual replaced by the donor's)")
    ax.set_ylabel("Δ expected confidence (SD units)")
    ax.set_title(f"PANL activation swap, {s['n_pairs']} pairs per condition "
                 f"(donor->recipient tercile)", fontsize=9)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    (res / "figures").mkdir(exist_ok=True)
    fig.savefig(res / "figures" / "swap.png", dpi=150)
    fig.savefig(res / "figures" / "swap.pdf")
    (res / "swap_metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k not in ("by_layer", "paired")}, indent=1))
    for k, v in m["paired"].items():
        print(k, {layer: round(x["est"], 3) for layer, x in v.items()})
    for c in conds:
        print(c, {layer: round(m["by_layer"][c][layer]["est"], 3) for layer in layers})


if __name__ == "__main__":
    main(sys.argv[1])
