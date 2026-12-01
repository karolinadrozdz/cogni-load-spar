"""How much of the PANL signal is already present before the answer (at AC)?

    python analyze_preanswer.py configs/minimal.yaml   # -> results/<run>/preanswer.json

At PANL's best layer (from metrics.json: R² peak for confidence, AUROC peak for correctness),
compare out-of-fold predictions of nested models built by stacking:

  - each high-dimensional block (AC residuals, PANL residuals) becomes one score: a ridge
    (confidence) or L2 logistic C=0.001 (correctness) probe whose training-row scores come from an
    inner grouped 5-fold CV and whose test-row scores come from the probe fit on the whole
    outer-training split;
  - an unpenalised low-dimensional model (OLS / logistic) combines the block scores with the 4
    log-prob summaries.

Unique R² of PANL over a baseline = R²(baseline + PANL) - R²(baseline); AUROC gain likewise.
Baselines: (a) AC, (b) AC + log-probs, and log-probs alone for reference. AC is taken at three
depths: the same layer as PANL, AC's own best layer, and every 4th layer concatenated (the
strongest pre-answer control). Outer and inner CV are grouped by question; CIs are bootstraps over
questions on the paired out-of-fold predictions.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from analyze import ALPHAS, LP, boot, load_run, make_folds  # noqa: E402

HERE = Path(__file__).parent


def probe(kind):
    if kind == "conf":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000))


def score(m, X, kind):
    return m.predict(X) if kind == "conf" else m.decision_function(X)


def block_scores(X, y, strat, groups, folds, kind, seed):
    """Per outer fold: (train-row scores from inner CV, test-row scores from a full-train fit)."""
    out = []
    for tr, te in folds:
        inner = make_folds(strat[tr], groups[tr], seed + 1)
        s_tr = np.zeros(len(tr))
        for itr, ite in inner:
            s_tr[ite] = score(probe(kind).fit(X[tr][itr], y[tr][itr]), X[tr][ite], kind)
        s_te = score(probe(kind).fit(X[tr], y[tr]), X[te], kind)
        out.append((s_tr, s_te))
    return out


def stacked(blocks, Z, y, folds, kind):
    """Out-of-fold predictions of the unpenalised combiner on the given block scores (+ Z)."""
    pred = np.zeros(len(y))
    for k, (tr, te) in enumerate(folds):
        F_tr = np.column_stack([b[k][0] for b in blocks] + ([Z[tr]] if Z is not None else []))
        F_te = np.column_stack([b[k][1] for b in blocks] + ([Z[te]] if Z is not None else []))
        sc = StandardScaler().fit(F_tr)
        if kind == "conf":
            m = LinearRegression().fit(sc.transform(F_tr), y[tr])
            pred[te] = m.predict(sc.transform(F_te))
        else:
            m = LogisticRegression(penalty=None, max_iter=5000).fit(sc.transform(F_tr), y[tr])
            pred[te] = m.decision_function(sc.transform(F_te))
    return pred


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    cache = HERE / "cache" / cfg["run"]
    res = HERE / "results" / cfg["run"]
    metrics = json.load(open(res / "metrics.json"))
    d, _ = load_run(cfg)
    groups, strat, seed = d.question_id.values, d.correct.values, cfg["seed"]
    folds = make_folds(strat, groups, seed)
    Z = d[LP].values
    ac = np.load(cache / "act_AC.npy", mmap_mode="r")
    pn = np.load(cache / "act_PANL.npy", mmap_mode="r")
    n_layers = ac.shape[1]
    multi = list(range(4, n_layers, 4))

    out = {"cv": "outer and inner StratifiedGroupKFold(5) by question_id", "tasks": {}}
    for kind, y, metric, peak_key in (("conf", d.expected_conf.values, r2_score, "peak_r2"),
                                      ("corr", d.correct.values, roc_auc_score, "peak_auroc")):
        lp_ = metrics[peak_key]["PANL"]["layer"]
        la = metrics[peak_key]["AC"]["layer"]
        X = {"PANL": pn[:, lp_].astype(np.float32),
             f"AC@{lp_} (same layer)": ac[:, lp_].astype(np.float32),
             f"AC@{la} (AC best)": ac[:, la].astype(np.float32),
             f"AC@{multi[0]}..{multi[-1]} step 4": ac[:, multi].astype(np.float32)
             .reshape(len(d), -1)}
        names = list(X)
        bs = dict(zip(names, Parallel(n_jobs=len(names))(
            delayed(block_scores)(X[k], y, strat, groups, folds, kind, seed) for k in names)))
        t = {"panl_layer": lp_, "ac_best_layer": la,
             "metric": "R2" if kind == "conf" else "AUROC", "models": {}, "gains": {}}
        preds = {"PANL": stacked([bs["PANL"]], None, y, folds, kind),
                 "LP": stacked([], Z, y, folds, kind),
                 "LP+PANL": stacked([bs["PANL"]], Z, y, folds, kind)}
        for a in names[1:]:
            preds[f"{a}"] = stacked([bs[a]], None, y, folds, kind)
            preds[f"{a}+PANL"] = stacked([bs[a], bs["PANL"]], None, y, folds, kind)
            preds[f"{a}+LP"] = stacked([bs[a]], Z, y, folds, kind)
            preds[f"{a}+LP+PANL"] = stacked([bs[a], bs["PANL"]], Z, y, folds, kind)
        for k, p in preds.items():
            t["models"][k] = boot(metric, y, p, groups=groups)
        gain = lambda yy, a, b: metric(yy, b) - metric(yy, a)  # noqa: E731
        t["gains"]["PANL over LP"] = boot(gain, y, preds["LP"], preds["LP+PANL"], groups=groups)
        for a in names[1:]:
            t["gains"][f"PANL over {a}"] = boot(gain, y, preds[a], preds[f"{a}+PANL"],
                                                groups=groups)
            t["gains"][f"PANL over {a}+LP"] = boot(gain, y, preds[f"{a}+LP"],
                                                   preds[f"{a}+LP+PANL"], groups=groups)
        out["tasks"][kind] = t
        print(kind, json.dumps(t["gains"], indent=1), flush=True)
    (res / "preanswer.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
