"""Follow-up numbers that need no model: per-class table, reversed-letter comparison, and
rank-normalised R² for both scales.

    python analyze_followups.py      # -> results/minimal/followups_tables.json
Needs cache/minimal, cache/numeric (act_*.npy, behaviour.parquet) and
results/letters_rev/behaviour.parquet.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.stats import norm, pearsonr, rankdata, spearmanr
from sklearn.metrics import r2_score, roc_auc_score

from analyze import boot, load_run, make_folds, oof_ridge

HERE = Path(__file__).parent
L = "ABCDEFGHIJ"


def per_class(d):
    t = d.groupby("conf_class").agg(n=("item", "size"), accuracy=("correct", "mean"),
                                    lp_mean=("lp_mean", "mean"),
                                    expected_conf=("expected_conf", "mean"))
    j = d[d.conf_class == 9]
    P = np.stack(j.probs.values)
    return {"table": {f"{L[k]} {10 * k}-{10 * k + 10}%": {c: float(v) for c, v in row.items()}
                      for k, row in t.iterrows()},
            "J_plurality_median": float(np.median(P[:, 9])),
            "J_runner_up_is_I": float((np.argsort(-P, 1)[:, 1] == 8).mean())}


def reversed_letters():
    f = pd.read_parquet(HERE / "results/minimal/behaviour.parquet")
    r = pd.read_parquet(HERE / "results/letters_rev/behaviour.parquet")
    m = f[f.item.isin(r.item)].merge(r, on="item", suffixes=("_f", "_r"))
    m = m[m.pos_ok_f & m.pos_ok_r]
    cf, cr = m.conf_class_f.astype(int), m.conf_class_r.astype(int)
    rng = np.random.default_rng(0)
    diff = []
    for _ in range(1000):
        i = rng.integers(0, len(m), len(m))
        diff.append(roc_auc_score(m.correct_f.values[i], m.expected_conf_f.values[i])
                    - roc_auc_score(m.correct_r.values[i], m.expected_conf_r.values[i]))
    return {"n": len(m), "same_answer": float((m.answer_f == m.answer_r).mean()),
            "argmax_top_bin_share_fwd": float(cf.value_counts().max() / len(m)),
            "argmax_top_bin_share_rev": float(cr.value_counts().max() / len(m)),
            "same_argmax_bin": float((cf == cr).mean()),
            "mean_prob_per_bin_fwd": np.stack(m.probs_f.values).mean(0).round(4).tolist(),
            "mean_prob_per_bin_rev": np.stack(m.probs_r.values).mean(0).round(4).tolist(),
            "spearman_expected_conf": float(spearmanr(m.expected_conf_f, m.expected_conf_r)[0]),
            "pearson_expected_conf": float(pearsonr(m.expected_conf_f, m.expected_conf_r)[0]),
            "auroc_fwd": float(roc_auc_score(m.correct_f, m.expected_conf_f)),
            "auroc_rev": float(roc_auc_score(m.correct_r, m.expected_conf_r)),
            "auroc_fwd_minus_rev": {"est": float(np.mean(diff)),
                                    "lo": float(np.percentile(diff, 2.5)),
                                    "hi": float(np.percentile(diff, 97.5))}}


def rank_r2_cell(run, pos, layer):
    cfg = yaml.safe_load(open(HERE / f"configs/{run}.yaml"))
    d, _ = load_run(cfg)
    g = d.question_id.values
    folds = make_folds(d.correct.values, g, cfg["seed"])
    y = norm.ppf((rankdata(d.expected_conf.values) - 0.5) / len(d))  # rank -> normal scores
    X = np.load(HERE / f"cache/{run}/act_{pos}.npy", mmap_mode="r")[:, layer].astype(np.float32)
    return f"{run}|{pos}|{layer}", boot(r2_score, y, oof_ridge(X, y, folds), groups=g)


def main():
    d, _ = load_run(yaml.safe_load(open(HERE / "configs/minimal.yaml")))
    out = {"per_class_minimal": per_class(d), "reversed_letters": reversed_letters()}
    e = pd.read_parquet(HERE / "cache/numeric/behaviour.parquet").query("pos_ok").expected_conf
    dev = (e - e.mean()) ** 2
    out["numeric_expected_conf"] = {"skew": float(e.skew()), "n_below_0.8": int((e < 0.8).sum()),
                                    "variance_share_below_0.8": float(dev[e < 0.8].sum()
                                                                      / dev.sum())}
    jobs = [("minimal", "PANL", 19), ("minimal", "AC", 18), ("minimal", "PANL+1", 18),
            ("numeric", "PANL", 29), ("numeric", "PANL", 19), ("numeric", "AC", 16),
            ("numeric", "PANL+1", 21)]
    out["rank_r2"] = dict(Parallel(n_jobs=len(jobs))(delayed(rank_r2_cell)(*j) for j in jobs))
    (HERE / "results/minimal/followups_tables.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
