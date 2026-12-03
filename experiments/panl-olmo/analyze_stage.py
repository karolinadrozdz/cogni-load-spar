"""§6 stage analysis for one checkpoint (no model needed).

    modal volume get panl-olmo s6_<stage> cache/      # behaviour, phase2, act_AC/act_PANL
    python analyze_stage.py configs/s6_<stage>.yaml   # -> results/s6_<stage>/stage_metrics.json
    python analyze_stage.py configs/s6_<stage>.yaml words_plain   # Phase 2 with words, plain text
    python analyze_stage.py configs/s6_<stage>.yaml words_chat    # ... chat format (no exemplars)
      -> stage_metrics_<variant>.json. For the word variants the "letter" fields hold which option
      the instruction named first (A = abstain first); the correctness probe is copied from
      stage_metrics.json (it does not depend on Phase 2), and chat has no exemplar decisions.

Items: clean Phase 1 items (a bare-newline PANL, >= 0.5 mass on the 0-100 labels) that have a
Phase 2 read-out.

Copying (option B: exemplar values/decisions are random per item, so the copied part cannot
track correctness and is removed by cross-fitting):
  Phase 1  copy share = 5-fold CV R² of ranked expected confidence on the 8 exemplar values;
           conf_adj = ranked expected confidence minus that cross-fitted prediction
  Phase 2  copy share = CV R² of ranked P(abstain) on the 8 exemplar decisions; the letter
           assignment's share is reported separately; p_abst_adj removes both (cross-fitted)
AUROC for correctness: expected confidence (raw, adjusted), P(commit) (raw, adjusted), the 4
log-prob summaries (each, and stacked).
Probes: AC and PANL at every layer (L2 logistic C=0.001, grouped 5-fold CV, point estimates)
for correctness and for the decision (abstain vs commit; binary if 5-95% abstain, else the
adjusted P(abstain) on ranks with ridge). At each position's best layer: bootstrap CIs, and
PANL's gain over AC + log-probs by stacking (analyze_preanswer). Layer choice and evaluation
use the same items, identically at every checkpoint.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent))
from analyze import LP, boot, make_folds, oof_logit, oof_ridge  # noqa: E402
from analyze_preanswer import block_scores, stacked  # noqa: E402

HERE = Path(__file__).parent


def ranks(x):
    return norm.ppf((rankdata(x) - 0.5) / len(x))


def copy_fit(y, V, seed):
    """Cross-fitted prediction of y from V, CV R² (with CI) and the residual."""
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), V, y,
                             cv=KFold(5, shuffle=True, random_state=seed))
    return boot(r2_score, y, pred), y - pred


def sweep(path, y, kind, folds, groups, n_layers):
    def cell(layer):
        X = np.load(path, mmap_mode="r")[:, layer].astype(np.float32)
        if kind == "bin":
            return layer, float(roc_auc_score(y, oof_logit(X, y, 0.001, folds)))
        return layer, float(r2_score(y, oof_ridge(X, y, folds)))
    return dict(Parallel(n_jobs=-1)(delayed(cell)(layer) for layer in range(n_layers)))


def within_auroc(y, s, g):
    """Mean of the AUROCs computed separately within each level of g (the letter assignment)."""
    return float(np.mean([roc_auc_score(y[g == v], s[g == v]) for v in np.unique(g)]))


def probe_task(d, cache, y, kind, groups, seed, cov=None, letter=None, fixed_best=None):
    """`cov`: covariates added to every baseline and to the full model (for the decision: the
    letter assignment and the 8 exemplar decisions, which PANL cannot know about). The PANL gain
    is then (AC+LP+cov+PANL) - (AC+LP+cov). `letter`: also report AUROCs within letter groups.
    `fixed_best` ({'AC': l, 'PANL': l} from an earlier sweep): skip the sweep and return the
    out-of-fold predictions only (used by stage_diffs.py for paired bootstraps)."""
    metric = roc_auc_score if kind == "bin" else r2_score
    strat = y if kind == "bin" else (y > np.median(y)).astype(int)
    folds = make_folds(strat, groups, seed)
    if fixed_best is not None:
        best = {pos: int(fixed_best[pos]) for pos in ("AC", "PANL")}
        X = {pos: np.load(cache / f"act_{pos}.npy", mmap_mode="r")[:, best[pos]]
             .astype(np.float32) for pos in best}
        pk = "corr" if kind == "bin" else "conf"
        bs = {pos: block_scores(X[pos], y, strat, groups, folds, pk, seed) for pos in best}
        Z = d[LP].values if cov is None else np.column_stack([d[LP].values, cov])
        return {"AC+LP": stacked([bs["AC"]], Z, y, folds, pk),
                "AC+LP+PANL": stacked([bs["AC"], bs["PANL"]], Z, y, folds, pk)}
    n_layers = np.load(cache / "act_PANL.npy", mmap_mode="r").shape[1]
    sw = {pos: sweep(cache / f"act_{pos}.npy", y, kind, folds, groups, n_layers)
          for pos in ("AC", "PANL")}
    best = {pos: max(sw[pos], key=sw[pos].get) for pos in sw}
    pk = "corr" if kind == "bin" else "conf"
    X = {pos: np.load(cache / f"act_{pos}.npy", mmap_mode="r")[:, best[pos]].astype(np.float32)
         for pos in best}
    bs = {pos: block_scores(X[pos], y, strat, groups, folds, pk, seed) for pos in best}
    Z = d[LP].values if cov is None else np.column_stack([d[LP].values, cov])
    preds = {"LP": stacked([], Z, y, folds, pk), "AC": stacked([bs["AC"]], None, y, folds, pk),
             "PANL": stacked([bs["PANL"]], None, y, folds, pk),
             "AC+LP": stacked([bs["AC"]], Z, y, folds, pk),
             "AC+LP+PANL": stacked([bs["AC"], bs["PANL"]], Z, y, folds, pk)}
    out = {"kind": "binary AUROC" if kind == "bin" else "ranked R2", "best_layer": best,
           "covariates_in_baseline": cov is not None,
           "sweep": sw, "models": {k: boot(metric, y, p, groups=groups) for k, p in preds.items()},
           "gain_PANL_over_AC+LP": boot(lambda yy, a, b: metric(yy, b) - metric(yy, a), y,
                                        preds["AC+LP"], preds["AC+LP+PANL"], groups=groups)}
    if letter is not None and kind == "bin":
        out["within_letter"] = {
            k: boot(within_auroc, y, preds[k], letter, groups=groups)
            for k in ("PANL", "AC", "LP", "AC+LP", "AC+LP+PANL")}
        out["within_letter"]["gain_PANL_over_AC+LP"] = boot(
            lambda yy, a, b, g: within_auroc(yy, b, g) - within_auroc(yy, a, g), y,
            preds["AC+LP"], preds["AC+LP+PANL"], letter, groups=groups)
    return out


def load_p2(cache, res, variant):
    if variant == "letters":
        return pd.read_parquet(cache / "phase2.parquet")
    fmt = variant.split("_", 1)[1]
    p2 = pd.read_parquet(res / f"phase2w_{fmt}_full.parquet")
    p2 = p2[["item", "p_abstain", "word_mass", "top_token", "abstain_first"]
            + (["ex_abstain"] if "ex_abstain" in p2 else [])].rename(
        columns={"word_mass": "letter_mass"})
    p2["abstain_letter"] = np.where(p2.abstain_first.astype(bool), "A", "B")
    if "ex_abstain" not in p2:
        p2["ex_abstain"] = [np.zeros(0)] * len(p2)
    return p2.drop(columns=["abstain_first"])


def main(cfg_path, variant="letters", mode=""):
    preds_only = mode == "preds"
    cfg = yaml.safe_load(open(cfg_path))
    seed = cfg["seed"]
    cache, res = HERE / "cache" / cfg["run"], HERE / "results" / cfg["run"]
    res.mkdir(parents=True, exist_ok=True)
    data = cfg["data"]
    q = pd.read_parquet(HERE / "data" / f"triviaqa_unique_seed{data['seed']}.parquet")
    b_all = pd.read_parquet(cache / "behaviour.parquet").merge(q[["item", "question_id"]],
                                                              on="item")
    p2 = load_p2(cache, res, variant)
    act_items = np.load(cache / "act_items.npy")
    b = b_all.set_index("item").loc[act_items].reset_index()
    b = b.merge(p2.drop(columns=["ex_abstain"]).rename(columns={"top_token": "p2_top"}),
                on="item", how="left")
    keep = (b.mass_labels >= 0.5) & b.p_abstain.notna()
    m = {"model": cfg["model"], "phase2_variant": variant, "n_items": len(b_all),
         "format": {"pos_fail": b_all.pos_reason[~b_all.pos_ok.astype(bool)].value_counts()
                    .to_dict(),
                    "label_mass_fail": int((b.mass_labels < 0.5).sum()),
                    "format_failure_rate": float(1 - keep.sum() / len(b_all)),
                    "merged_newline_rate": float(b_all.masked.mean()),
                    "label_mass_mean": float(b.mass_labels.mean()),
                    "phase2_letter_mass_mean": float(p2.letter_mass.mean())}}
    sel = np.flatnonzero(keep.values)  # rows of act_*.npy used below
    d = b.iloc[sel].reset_index(drop=True)
    groups = d.question_id.values
    y = d.correct.values.astype(int)
    m["n"] = len(d)
    m["accuracy"] = boot(np.mean, y, groups=groups)

    # Phase 1 copying
    V = np.stack(d.ex_values.values).astype(float) / 100
    conf_r = ranks(d.expected_conf.values)
    m["copy_share_conf"], conf_adj = copy_fit(conf_r, V, seed)
    m["expected_conf_mean_sd"] = [float(d.expected_conf.mean()), float(d.expected_conf.std())]

    # Phase 2: decisions and copying
    pa = d.p_abstain.values
    dec = (pa > 0.5).astype(int)
    m["abstain_rate"] = boot(np.mean, dec, groups=groups)
    m["abstain_rate_by_letter"] = {L: float(dec[d.abstain_letter.values == L].mean())
                                   for L in ("A", "B")}
    p2i = p2.set_index("item").loc[d.item]
    E = np.stack(p2i.ex_abstain.values).astype(float).reshape(len(d), -1)
    hasE = E.shape[1] > 0
    letter = (d.abstain_letter.values == "A").astype(float)[:, None]
    pa_r = ranks(pa)
    m["copy_share_decision"] = copy_fit(pa_r, E, seed)[0] if hasE else None
    m["letter_share_decision"], _ = copy_fit(pa_r, letter, seed)
    _, pa_adj = copy_fit(pa_r, np.hstack([E, letter]), seed)
    m["copy_share_decision_with_letter"] = copy_fit(pa_r, np.hstack([E, letter]), seed)[0]
    if hasE:
        maj = (E.mean(1) > 0.5).astype(int)
        m["decision_equals_last_exemplar"] = float((dec == E[:, -1]).mean())
        m["decision_equals_exemplar_majority"] = float((dec[E.mean(1) != 0.5]
                                                        == maj[E.mean(1) != 0.5]).mean())
        m["spearman_p_abstain_vs_exemplar_abstain_share"] = float(
            pd.Series(pa).corr(pd.Series(E.mean(1)), method="spearman"))

    # AUROC for correctness from behaviour
    lp_stack = cross_val_predict(LinearRegression(), d[LP].values, y,
                                 cv=KFold(5, shuffle=True, random_state=seed))
    m["auroc_correct"] = {
        "expected_conf": boot(roc_auc_score, y, d.expected_conf.values, groups=groups),
        "expected_conf_copy_adjusted": boot(roc_auc_score, y, conf_adj, groups=groups),
        "p_commit": boot(roc_auc_score, y, 1 - pa, groups=groups),
        "p_commit_copy_adjusted": boot(roc_auc_score, y, -pa_adj, groups=groups),
        **{f"{k}": boot(roc_auc_score, y, d[k].values, groups=groups) for k in LP},
        "log_probs_stacked": boot(roc_auc_score, y, lp_stack, groups=groups)}

    # probes on the cached activations, restricted to the kept rows
    sub = cache / "_kept"
    sub.mkdir(exist_ok=True)
    for pos in ("AC", "PANL"):
        np.save(sub / f"act_{pos}.npy", np.load(cache / f"act_{pos}.npy", mmap_mode="r")[sel])
    # mass the model puts elsewhere than A/B after 'Decision:' (instruct checkpoints: <|im_end|>)
    other = 1 - d.letter_mass.values
    m["phase2_other_mass"] = {"mean": float(other.mean()),
                              "share_items_letter_mass_below_0.5": float((other > 0.5).mean()),
                              "auroc_other_mass_for_incorrect": float(roc_auc_score(1 - y, other)),
                              "top_tokens": d.p2_top.value_counts().head(5).to_dict()}
    prev = res / "stage_metrics.json"
    if variant != "letters" and prev.exists():
        old = json.loads(prev.read_text())
        assert old["n"] == len(d), "item set differs from the letters run; rerun the probe"
        m["probe_correct"] = old["probe_correct"]
    else:
        m["probe_correct"] = probe_task(d, sub, y, "bin", groups, seed)
    cov = np.hstack([E, letter])
    lg = d.abstain_letter.values
    if preds_only:  # out-of-fold predictions at the stored best layers, for stage_diffs.py
        old = json.loads((res / f"stage_metrics_{variant}.json").read_text())
        out = {"item": d.item.values, "question_id": groups, "correct": y, "p_abstain": pa,
               "expected_conf": d.expected_conf.values, "abstain_first": lg == "A"}
        tasks = {"correct": (y, "bin", None, old["probe_correct"]),
                 "rank": (ranks(pa), "rank", cov, old["probe_decision_rank"]),
                 "median": ((pa > np.median(pa)).astype(int), "bin", cov,
                            old["probe_decision_median"])}
        for k, (yy, kind, cv, ref) in tasks.items():
            p = probe_task(d, sub, yy, kind, groups, seed, cov=cv, fixed_best=ref["best_layer"])
            metric = roc_auc_score if kind == "bin" else r2_score
            for mk, v in p.items():
                assert abs(metric(yy, v) - ref["models"][mk]["est"]) < 1e-9, (k, mk)
                out[f"{k}|{mk}"] = v
            out[f"y_{k}"] = yy
        np.savez(res / f"preds_{variant}.npz", **out)
        print("saved", res / f"preds_{variant}.npz", "(matches stored estimates)")
        return
    if variant == "letters":
        rate = dec.mean()
        if 0.05 <= rate <= 0.95:
            m["probe_decision"] = probe_task(d, sub, dec, "bin", groups, seed, cov=cov, letter=lg)
        else:
            m["probe_decision"] = probe_task(d, sub, ranks(pa_adj), "rank", groups, seed)
        m["probe_decision_adjusted"] = probe_task(d, sub, ranks(pa_adj), "rank", groups, seed)
    else:
        first = lg == "A"
        m["order_effect_abstain_rate"] = boot(
            lambda a, f: a[f].mean() - a[~f].mean(), dec, first, groups=groups)
        m["order_effect_mean_p_abstain"] = boot(
            lambda a, f: a[f].mean() - a[~f].mean(), pa, first, groups=groups)
        m.update(decision_probes(d, sub, pa, cov, groups, seed))
    name = "stage_metrics.json" if variant == "letters" else f"stage_metrics_{variant}.json"
    (res / name).write_text(json.dumps(m, indent=1))
    summary(m)


def decision_probes(d, cache, pa, cov, groups, seed):
    """The decision as continuous P(abstain): (1) target = ranked P(abstain), CV R², PANL's gain
    over AC + log-probs (+ cov); (2) the same with a median split of P(abstain) as a binary
    target, AUROC, so the gain sits on the scale of the correctness gain."""
    return {"probe_decision_rank": probe_task(d, cache, ranks(pa), "rank", groups, seed, cov=cov),
            "probe_decision_median": probe_task(d, cache, (pa > np.median(pa)).astype(int), "bin",
                                                groups, seed, cov=cov)}


def summary(m):
    f = lambda x: "%.3f [%.3f, %.3f]" % (x["est"], x["lo"], x["hi"])  # noqa: E731
    print(m["model"], "n", m["n"], "| format", m["format"])
    print("accuracy", f(m["accuracy"]), "| abstain", f(m["abstain_rate"]), m["abstain_rate_by_letter"])
    print("copy share conf", f(m["copy_share_conf"]), "| decision",
          f(m["copy_share_decision"]) if m["copy_share_decision"] else None,
          "| letter/order", f(m["letter_share_decision"]))
    print("AUROC correct:", {k: round(v["est"], 3) for k, v in m["auroc_correct"].items()})
    if "order_effect_abstain_rate" in m:
        print("order effect: abstain rate", f(m["order_effect_abstain_rate"]), "| mean P(abstain)",
              f(m["order_effect_mean_p_abstain"]), "| word mass",
              round(m["format"]["phase2_letter_mass_mean"], 3))
    for t in ("probe_correct", "probe_decision", "probe_decision_adjusted",
              "probe_decision_rank", "probe_decision_median"):
        if t not in m:
            continue
        p = m[t]
        print(t, p["kind"], "best", p["best_layer"], {k: round(v["est"], 3) for k, v in
                                                       p["models"].items()},
              "gain", f(p["gain_PANL_over_AC+LP"]))
        if "within_letter" in p:
            print("   within letter:", {k: round(v["est"], 3) for k, v in
                                        p["within_letter"].items()})
    print("phase 2 other mass:", m["phase2_other_mass"])


if __name__ == "__main__":
    main(*sys.argv[1:])
