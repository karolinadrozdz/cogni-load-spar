"""Steps 2 and 4 from cached activations (no model needed).

    modal volume get panl-olmo minimal/ cache/      # behaviour.parquet + act_*.npy (~2.7 GB)
    python analyze.py configs/minimal.yaml           # -> results/minimal/{metrics.json,figures/}

Every number is computed over the items with a clean PANL (pos_ok). Probes are 5-fold CV and
every score is out of fold. CIs are percentile bootstraps over items (1,000 resamples) on those
out-of-fold predictions.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from panl.common import POSITIONS  # noqa: E402

HERE = Path(__file__).parent
B = 1000
ALPHAS = np.logspace(-1, 6, 15)
LP = ["lp_mean", "lp_sum", "lp_min", "lp_first"]


def make_folds(strat, groups, seed):
    """5 CV folds, grouped by question so that duplicate questions (TriviaQA rc.nocontext
    repeats questions) never sit in both train and test; stratified on correctness."""
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
        np.zeros(len(strat)), strat, groups))


def boot(fn, *arrs, seed=0, groups=None):
    """Point estimate and percentile 95% CI of fn(*arrs) over resamples of items, or of whole
    groups (questions) when `groups` is given, so duplicates are resampled together."""
    rng = np.random.default_rng(seed)
    n = len(arrs[0])
    point = fn(*arrs)
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    vals = []
    for _ in range(B):
        if groups is None:
            i = rng.integers(0, n, n)
        else:
            i = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        try:
            vals.append(fn(*(a[i] for a in arrs)))
        except ValueError:  # a resample with one class
            pass
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"est": float(point), "lo": float(lo), "hi": float(hi)}


def ece(p, y, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def max_share(c):
    return np.bincount(c, minlength=10).max() / len(c)


def oof_ridge(X, y, folds):
    pred = np.zeros(len(y))
    for tr, te in folds:
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def oof_ridge_resid(X, Z, y, folds):
    """Log-prob baseline (OLS on Z), then ridge on X for its residual, both fit in-fold.
    Returns out-of-fold predictions of the baseline alone and of baseline + X."""
    base, full = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in folds:
        ols = LinearRegression().fit(Z[tr], y[tr])
        r = y[tr] - ols.predict(Z[tr])
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)).fit(X[tr], r)
        base[te] = ols.predict(Z[te])
        full[te] = base[te] + m.predict(X[te])
    return base, full


def oof_logit(X, y, C, folds):
    pred = np.zeros(len(y))
    for tr, te in folds:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        pred[te] = m.fit(X[tr], y[tr]).decision_function(X[te])
    return pred


def probe_cell(path, pos, layer, conf, corr, Z, C, folds, groups):
    X = np.load(path, mmap_mode="r")[:, layer].astype(np.float32)
    pr = oof_ridge(X, conf, folds)
    pc = oof_logit(X, corr, C, folds)
    out = {"pos": pos, "layer": layer, "r2": boot(r2_score, conf, pr, groups=groups),
           "auroc": boot(roc_auc_score, corr, pc, groups=groups)}
    if pos == "PANL":
        base, full = oof_ridge_resid(X, Z, conf, folds)
        out["r2_lp_only"] = boot(r2_score, conf, base, groups=groups)
        out["r2_lp_plus_panl"] = boot(r2_score, conf, full, groups=groups)
        out["unique_r2_panl"] = boot(lambda y, a, b: r2_score(y, b) - r2_score(y, a),
                                     conf, base, full, groups=groups)
    return out


def behaviour(d):
    y, e, c = d.correct.values, d.expected_conf.values, d.conf_class.values
    g = d.question_id.values
    return {
        "n": len(d), "n_questions": int(d.question_id.nunique()),
        "accuracy": boot(np.mean, y, groups=g),
        "class_hist": bin_hist(c),
        "max_class_share": boot(max_share, c, groups=g),
        "auroc_expected_conf": boot(roc_auc_score, y, e, groups=g),
        "auroc_lp_mean": boot(roc_auc_score, y, d.lp_mean.values, groups=g),
        **{f"auroc_{k}": boot(roc_auc_score, y, d[k].values, groups=g) for k in LP[1:]},
        "ece": boot(ece, e, y.astype(float), groups=g),
        "mean_expected_conf": boot(np.mean, e, groups=g),
    }


def plot_layers(cells, key, ylabel, path, title):
    fig, ax = plt.subplots(figsize=(7, 4))
    for pos in POSITIONS:
        cs = sorted((c for c in cells if c["pos"] == pos), key=lambda c: c["layer"])
        L = [c["layer"] for c in cs]
        ax.plot(L, [c[key]["est"] for c in cs], label=pos)
        ax.fill_between(L, [c[key]["lo"] for c in cs], [c[key]["hi"] for c in cs], alpha=0.2)
    ax.set_xlabel("residual stream after layer (0 = embeddings)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def bin_hist(c):
    return {f"{10 * k}-{10 * k + 10}": int((c == k).sum()) for k in range(10)}


def load_run(cfg):
    """(clean items in activation order, all items), both with question_id attached."""
    cache = HERE / "cache" / cfg["run"]
    data = cfg["data"]
    name = (f"triviaqa_unique_seed{data['seed']}" if data.get("unique")
            else f"triviaqa_{data['n_items']}_seed{data['seed']}")
    q = pd.read_parquet(HERE / "data" / f"{name}.parquet")
    d_all = pd.read_parquet(cache / "behaviour.parquet").merge(q[["item", "question_id"]],
                                                              on="item")
    items = np.load(cache / "act_items.npy")
    d = d_all.set_index("item").loc[items].reset_index()
    assert d.pos_ok.all()
    d["conf_class"] = d.conf_class.astype(int)  # float in the parquet: NaN on non-ok rows
    return d, d_all


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    cache = HERE / "cache" / cfg["run"]
    res = HERE / "results" / cfg["run"]
    (res / "figures").mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]

    d, d_all = load_run(cfg)
    groups = d.question_id.values
    folds = make_folds(d.correct.values, groups, seed)
    m = {"n_items": len(d_all), "n_pos_ok": len(d), "n_questions": int(d.question_id.nunique()),
         "cv": "StratifiedGroupKFold(5) by question_id; bootstrap over questions",
         "pos_reasons": d_all.pos_reason.value_counts().to_dict(),
         "masked": int(d_all.masked.sum()),
         "masked_tokens": d_all.masked_token.value_counts().to_dict(),
         "masked_and_pos_ok": int(d.masked.sum())}
    m["masked_rate"] = boot(np.mean, d_all.masked.values.astype(float))

    m["behaviour"] = behaviour(d)
    m["behaviour_unmasked_only"] = behaviour(d[~d.masked])
    mk, um = d[d.masked], d[~d.masked]
    if len(mk) > 1:
        m["masked_vs_rest"] = {
            "n_masked": len(mk), "mean_conf_masked": float(mk.expected_conf.mean()),
            "mean_conf_rest": float(um.expected_conf.mean()),
            "mannwhitney_p": float(mannwhitneyu(mk.expected_conf, um.expected_conf).pvalue),
            "class_hist_masked": bin_hist(mk.conf_class.values),
            "accuracy_masked": float(mk.correct.mean())}

    conf, corr = d.expected_conf.values, d.correct.values
    Z = d[LP].values
    L1 = np.load(cache / "act_PANL.npy", mmap_mode="r").shape[1]
    jobs = [(cache / f"act_{p}.npy", p, layer) for p in POSITIONS for layer in range(L1)]
    cells = Parallel(n_jobs=-1, verbose=5)(
        delayed(probe_cell)(path, p, layer, conf, corr, Z, 0.001, folds, groups)
        for path, p, layer in jobs)
    m["cells"] = cells
    peak = {p: max((c for c in cells if c["pos"] == p), key=lambda c: c["r2"]["est"])
            for p in POSITIONS}
    m["peak_r2"] = {p: {"layer": c["layer"], **c["r2"]} for p, c in peak.items()}
    m["peak_auroc"] = {p: {"layer": c["layer"], **c["auroc"]} for p, c in
                       ((p, max((c for c in cells if c["pos"] == p),
                                key=lambda c: c["auroc"]["est"])) for p in POSITIONS)}
    panl = [c for c in cells if c["pos"] == "PANL"]
    best = max(panl, key=lambda c: c["unique_r2_panl"]["est"])
    m["variance_partition"] = {"layer": best["layer"], "r2_lp_only": best["r2_lp_only"],
                               "r2_panl_only": best["r2"],
                               "r2_lp_plus_panl": best["r2_lp_plus_panl"],
                               "unique_r2_panl": best["unique_r2_panl"]}

    fig = res / "figures"
    plot_layers(cells, "r2", "CV R² (expected confidence)", fig / "decode_conf_r2",
                f"{cfg['model']}: ridge decoding of expected confidence")
    plot_layers(cells, "auroc", "CV AUROC (correctness)", fig / "decode_correct_auroc",
                f"{cfg['model']}: logistic (C=0.001) decoding of correctness")
    (res / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "cells"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
