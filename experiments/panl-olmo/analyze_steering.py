"""Step 5 from results/<run>/steering.json (no model needed).

    python analyze_steering.py configs/minimal.yaml   # -> results/<run>/steering_metrics.json, figure

Effect at a layer = mean over items of [shift(+5) - shift(-5)] in expected confidence at CC.
CIs: percentile bootstrap over the steered items (1,000 resamples).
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
CONDS = ["PANL", "PANL+1", "AC", "random@PANL"]
B = 1000


def ci(x, seed=0):
    rng = np.random.default_rng(seed)
    v = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return {"est": float(x.mean()), "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5))}


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    res = HERE / "results" / cfg["run"]
    s = json.load(open(res / "steering.json"))
    layers, scales = s["layers"], s["scales"]
    sh = {k: np.array(v) for k, v in s["shifts"].items()}
    n = len(s["base"])
    zero = np.zeros(n)
    get = lambda c, layer, k: zero if k == 0 else sh[f"{c}|{layer}|{k}"]  # noqa: E731

    m = {"n_items": n, "frac": s["frac"], "base_vs_stored_maxdiff": s["base_vs_stored_maxdiff"],
         "by_layer": {}}
    for c in CONDS:
        m["by_layer"][c] = {
            layer: {"effect": ci(get(c, layer, 5) - get(c, layer, -5)),
                    **{f"shift_{k}": float(get(c, layer, k).mean()) for k in scales}}
            for layer in layers}
    peak = {c: max(layers, key=lambda layer: m["by_layer"][c][layer]["effect"]["est"])
            for c in CONDS}
    m["peak"] = {c: {"layer": peak[c], **m["by_layer"][c][peak[c]]} for c in CONDS}
    pl = peak["PANL"]
    means = [m["by_layer"]["PANL"][pl][f"shift_{k}"] for k in scales]
    m["panl_monotone_at_peak"] = bool(np.all(np.diff(means) > 0))
    m["panl_monotone_layers"] = [layer for layer in layers if np.all(np.diff(
        [m["by_layer"]["PANL"][layer][f"shift_{k}"] for k in scales]) > 0)]
    eff = lambda c, layer: get(c, layer, 5) - get(c, layer, -5)  # noqa: E731
    # PANL at its peak vs each control at the control's own peak (paired over items)
    m["panl_minus_control"] = {c: ci(eff("PANL", pl) - eff(c, peak[c])) for c in CONDS[1:]}
    # and vs each control at the same layer
    m["panl_minus_control_same_layer"] = {c: ci(eff("PANL", pl) - eff(c, pl)) for c in CONDS[1:]}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in CONDS:
        e = [m["by_layer"][c][layer]["effect"] for layer in layers]
        axes[0].plot(layers, [x["est"] for x in e], label=c)
        axes[0].fill_between(layers, [x["lo"] for x in e], [x["hi"] for x in e], alpha=0.2)
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_xlabel("layer steered")
    axes[0].set_ylabel("Δ expected confidence, scale +5 minus −5")
    axes[0].set_title(f"steering effect by layer ({n} items, {s['frac']:.0%} of residual norm per unit)",
                      fontsize=9)
    axes[0].legend(fontsize=8)
    for c in CONDS:
        axes[1].plot(scales, [m["by_layer"][c][peak["PANL"]][f"shift_{k}"] for k in scales],
                     marker="o", label=c)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("scale")
    axes[1].set_ylabel("mean Δ expected confidence")
    axes[1].set_title(f"dose-response at PANL's peak layer {pl}", fontsize=9)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    (res / "figures").mkdir(exist_ok=True)
    fig.savefig(res / "figures" / "steering.png", dpi=150)
    fig.savefig(res / "figures" / "steering.pdf")
    (res / "steering_metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "by_layer"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
