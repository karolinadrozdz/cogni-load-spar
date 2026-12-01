"""Phase 2 commit/abstain on the final model (paper 3), from results/<run>/commit.json and the
Phase 1 cache (no model needed).

    python analyze_commit.py configs/minimal.yaml    # -> results/<run>/commit_metrics.json

Per prompt variant: abstention rate (P(abstain) > 0.5), letter mass, AUROC of P(commit) for
correctness, AUROC of verbal expected confidence and of correctness for the commit decision.

Predictability of abstention (variants 'neutral' and 'caution'): the target is the binary
decision if at least 5% of items abstain, else P(abstain) on ranks (rank -> normal scores).
Layer sweep for AC and PANL (probe: logistic C=0.001 for binary, ridge for ranks), then at each
position's best layer the stacked models of analyze_preanswer.py: log-probs, AC, PANL, and PANL's
gain over AC + log-probs. Grouped CV and bootstrap by question throughout.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import r2_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from analyze import LP, boot, load_run, make_folds, oof_logit, oof_ridge  # noqa: E402
from analyze_preanswer import block_scores, stacked  # noqa: E402

HERE = Path(__file__).parent


def sweep_cell(path, layer, y, kind, folds, groups):
    X = np.load(path, mmap_mode="r")[:, layer].astype(np.float32)
    if kind == "bin":
        return layer, boot(roc_auc_score, y, oof_logit(X, y, 0.001, folds), groups=groups)
    return layer, boot(r2_score, y, oof_ridge(X, y, folds), groups=groups)


def predictability(d, cache, p_abst, seed):
    groups = d.question_id.values
    rate = float((p_abst > 0.5).mean())
    if rate >= 0.05:
        kind, y, metric = "bin", (p_abst > 0.5).astype(int), roc_auc_score
    else:
        kind, metric = "rank", r2_score
        y = norm.ppf((rankdata(p_abst) - 0.5) / len(p_abst))
    strat = (p_abst > np.median(p_abst)).astype(int) if kind == "rank" else y
    folds = make_folds(strat, groups, seed)
    out = {"target": "abstain (binary), AUROC" if kind == "bin" else "P(abstain) ranks, R2",
           "sweep": {}}
    n_layers = np.load(cache / "act_PANL.npy", mmap_mode="r").shape[1]
    for pos in ("AC", "PANL"):
        res = Parallel(n_jobs=-1)(delayed(sweep_cell)(cache / f"act_{pos}.npy", layer, y, kind,
                                                      folds, groups) for layer in range(n_layers))
        out["sweep"][pos] = {layer: r for layer, r in res}
    best = {pos: max(out["sweep"][pos], key=lambda layer: out["sweep"][pos][layer]["est"])
            for pos in ("AC", "PANL")}
    out["best_layer"] = best
    pk = "conf" if kind == "rank" else "corr"  # analyze_preanswer: ridge+OLS vs logistic
    bs = {pos: block_scores(np.load(cache / f"act_{pos}.npy", mmap_mode="r")[:, best[pos]]
                            .astype(np.float32), y, strat, groups, folds, pk, seed)
          for pos in ("AC", "PANL")}
    Z = d[LP].values
    preds = {"LP": stacked([], Z, y, folds, pk), "AC": stacked([bs["AC"]], None, y, folds, pk),
             "PANL": stacked([bs["PANL"]], None, y, folds, pk),
             "AC+LP": stacked([bs["AC"]], Z, y, folds, pk),
             "AC+LP+PANL": stacked([bs["AC"], bs["PANL"]], Z, y, folds, pk)}
    out["models"] = {k: boot(metric, y, p, groups=groups) for k, p in preds.items()}
    out["gain_PANL_over_AC+LP"] = boot(lambda yy, a, b: metric(yy, b) - metric(yy, a), y,
                                       preds["AC+LP"], preds["AC+LP+PANL"], groups=groups)
    return out


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    cache, res = HERE / "cache" / cfg["run"], HERE / "results" / cfg["run"]
    d, _ = load_run(cfg)
    c = json.load(open(res / "commit.json"))
    assert c["items"] == d.item.tolist()
    groups, y_corr, conf = d.question_id.values, d.correct.values, d.expected_conf.values
    m = {"n": len(d), "variants": {}}
    for var, v in c["variants"].items():
        pa = np.array(v["p_abstain"])
        mass = np.array(v["p_A"]) + np.array(v["p_B"])
        ab = (pa > 0.5).astype(int)
        r = {"abstain_letter": v["abstain_letter"], "letter_mass_mean": float(mass.mean()),
             "letter_mass_min": float(mass.min()),
             "top_tokens": dict(zip(*np.unique(v["top_token"], return_counts=True))),
             "abstain_rate": boot(np.mean, ab, groups=groups),
             "mean_p_abstain": float(pa.mean()),
             "auroc_p_commit_for_correct": boot(roc_auc_score, y_corr, 1 - pa, groups=groups),
             "spearman_p_abstain_vs_expected_conf": float(spearmanr(pa, conf)[0])}
        r["top_tokens"] = {k: int(n) for k, n in r["top_tokens"].items()}
        if 0 < ab.sum() < len(ab):
            r["auroc_expected_conf_for_commit"] = boot(roc_auc_score, 1 - ab, conf, groups=groups)
            r["auroc_correct_for_commit"] = boot(roc_auc_score, 1 - ab, y_corr, groups=groups)
        # continuous version, always: how well each predicts P(commit)
        r["spearman_p_commit_vs_correct"] = float(spearmanr(1 - pa, y_corr)[0])
        m["variants"][var] = r
        print(var, json.dumps({k: r[k] for k in ("abstain_rate", "letter_mass_mean",
                                                 "auroc_p_commit_for_correct")}), flush=True)
    pa_n, pa_s = (np.array(c["variants"][k]["p_abstain"]) for k in ("neutral", "neutral_swap"))
    m["letter_swap"] = {"spearman_p_abstain": float(spearmanr(pa_n, pa_s)[0]),
                        "same_decision": float(((pa_n > 0.5) == (pa_s > 0.5)).mean())}
    m["predictability"] = {var: predictability(d, cache, np.array(c["variants"][var]["p_abstain"]),
                                               cfg["seed"]) for var in ("neutral", "caution")}
    (res / "commit_metrics.json").write_text(json.dumps(m, indent=1))
    for var, p in m["predictability"].items():
        print(var, p["target"], "best", p["best_layer"],
              {k: round(v["est"], 3) for k, v in p["models"].items()},
              "gain", {k: round(v, 3) for k, v in p["gain_PANL_over_AC+LP"].items()})


if __name__ == "__main__":
    main(sys.argv[1])
