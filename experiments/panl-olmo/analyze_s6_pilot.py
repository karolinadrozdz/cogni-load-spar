"""§6 pilot: base and final model x letters and 0-100, plain-text few-shot option B.

    python analyze_s6_pilot.py     # reads results/s6_pilot_*/behaviour.parquet -> results/s6_pilot.json

Per cell:
  format failures   no bare newline within 32 tokens, empty answer, or < 0.5 of the next-token
                    mass on the rating labels after 'Confidence:'
  merged newline    the unmasked model would have merged its newline (masked items)
  accuracy, AUROC   expected confidence for correctness (sanity check: > 0.60)
  copying           (1) Spearman of expected confidence with the last exemplar's value and with
                    the mean of the 8 values; (2) 5-fold CV R² of ranked expected confidence on
                    the 8 exemplar values (position-specific ridge); (3) how often the argmax
                    rating equals the last exemplar's rating, vs a permutation baseline
CIs: bootstrap over items (questions are unique), 1,000 resamples.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict

HERE = Path(__file__).parent
CELLS = ["base_letters", "base_numeric", "inst_letters", "inst_numeric"]
B = 1000


def boot(fn, *a, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        i = rng.integers(0, len(a[0]), len(a[0]))
        try:
            v.append(fn(*(x[i] for x in a)))
        except ValueError:
            pass
    return {"est": float(fn(*a)), "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5))}


def sp(x, y):
    return spearmanr(x, y)[0]


def cell(name):
    b = pd.read_parquet(HERE / "results" / f"s6_pilot_{name}" / "behaviour.parquet")
    numeric = name.endswith("numeric")
    n = len(b)
    label_ok = b.mass_labels >= 0.5
    ok = b[b.pos_ok & label_ok].copy()
    out = {"n": n, "pos_fail": b.pos_reason[~b.pos_ok].value_counts().to_dict(),
           "label_mass_fail": int((b.pos_ok & ~label_ok).sum()),
           "format_failure_rate": float(1 - len(ok) / n),
           "merged_newline_rate": float(b.masked.mean()),
           "merged_tokens": b.masked_token.value_counts().to_dict(),
           "retok_consistent": float(b.retok_consistent.mean()),
           "label_mass_mean": float(b.mass_labels.mean()), "n_ok": len(ok)}
    y, e = ok.correct.values, ok.expected_conf.values
    out["accuracy"] = boot(np.mean, y)
    out["auroc_expected_conf"] = boot(roc_auc_score, y, e)
    out["expected_conf_mean_sd"] = [float(e.mean()), float(e.std())]
    vals = np.stack(ok.ex_values.values).astype(float) / 100  # (n, 8), exemplar order
    last, mean = vals[:, -1], vals.mean(1)
    out["spearman_last_value"] = boot(sp, e, last)
    out["spearman_mean_value"] = boot(sp, e, mean)
    yr = norm.ppf((rankdata(e) - 0.5) / len(e))
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), vals, yr,
                             cv=KFold(5, shuffle=True, random_state=0))
    out["cv_r2_rank_conf_on_8_values"] = boot(r2_score, yr, pred)
    # the copied component is independent of correctness by construction: remove it
    out["auroc_after_removing_copy"] = boot(roc_auc_score, y, yr - pred)
    out["spearman_by_exemplar_position"] = [float(sp(e, vals[:, j])) for j in range(8)]
    # argmax rating == last exemplar's rating (numeric: the number; letters: the 10% bin)
    if numeric:
        arg, lastlab = ok.argmax_label.values.astype(int), (last * 100).round().astype(int)
    else:
        arg = ok.conf_class.values.astype(int)
        lastlab = np.minimum((last * 100).round().astype(int) // 10, 9)
    rate = float((arg == lastlab).mean())
    rng = np.random.default_rng(0)
    perm = [float((arg == rng.permutation(lastlab)).mean()) for _ in range(B)]
    out["argmax_equals_last"] = {"rate": rate, "perm_baseline": float(np.mean(perm)),
                                 "perm_p": float((np.array(perm) >= rate).mean())}
    out["argmax_hist"] = pd.Series(arg).value_counts().head(8).to_dict()
    out["correct_vs_value_spearman_check"] = float(sp(y, last))  # ~0 by construction
    out["examples"] = ok[["answer", "correct", "expected_conf"]].head(8).to_dict("records")
    return out


def main():
    res = {c: cell(c) for c in CELLS if (HERE / "results" / f"s6_pilot_{c}").exists()}
    (HERE / "results" / "s6_pilot.json").write_text(json.dumps(res, indent=1, default=str))
    f = lambda x: "%.3f [%.3f, %.3f]" % (x["est"], x["lo"], x["hi"])  # noqa: E731
    for c, r in res.items():
        print(f"== {c}: n_ok {r['n_ok']}/{r['n']}, format fail {r['format_failure_rate']:.3f} "
              f"{r['pos_fail']} label-mass fail {r['label_mass_fail']}, merged "
              f"{r['merged_newline_rate']:.3f}, label mass {r['label_mass_mean']:.3f}, "
              f"retok {r['retok_consistent']:.3f}")
        print("   acc", f(r["accuracy"]), "AUROC", f(r["auroc_expected_conf"]),
              "conf mean/sd %.3f/%.3f" % tuple(r["expected_conf_mean_sd"]))
        print("   copy: rho(last)", f(r["spearman_last_value"]), "rho(mean)",
              f(r["spearman_mean_value"]), "CV R2(8 values)", f(r["cv_r2_rank_conf_on_8_values"]))
        print("   by position", np.round(r["spearman_by_exemplar_position"], 2).tolist(),
              "argmax==last", r["argmax_equals_last"], "argmax hist", r["argmax_hist"])


if __name__ == "__main__":
    main()
