"""Outcomes of steer-<model>-<tag> runs written by steering_modal.py.

    python analyze_steering.py results/steer-<model>-<tag> [--harness results/<harness tag>] [--routes <csv>]
    python analyze_steering.py results/steer-<model>-<tag> --trace-diag    # trace_diag stage -> trace_diag.md
    python analyze_steering.py --stages <run> [<run> ...] [--out f.md]    # STEERING-STAGES-SPEC Step 1 (gate --plan stages)
    python analyze_steering.py --decision <run> [<run> ...] [--out f.md]  # Step 2 (decision stage)
    python analyze_steering.py <run> --harness results/<harness tag> --step3 [--out f.md]   # Step 3 tables

Single run (writes STEERING-RESULTS.md, numbers only, in the run dir): the no-trace gate and the reasoning-mode
conditions. Swing = P(abstain | alpha=-2) - P(abstain | alpha=+2), paired over items, bootstrap 95% CI (positive:
steering towards low confidence raises abstention). Slopes: GLM of abstain (logit) or log(1 + reasoning_tokens) on
alpha, SE clustered by item. P1 right/wrong = the item's unsteered no-trace Phase 1 answer (pre-trace runs: the harness
run's Phase 1 answer, plus a vector-validity table from vectors.pt; runs with neither: --harness's Phase 1). In
reasoning mode alpha=0 is one unsteered run shared by every condition at that temperature. By-route swings need
--routes (question_index, route in resolve/judge/mixed: judge labels of the alpha=0 traces from trace_labels/). Gate:
at the layer with the largest real swing, abstention monotone in -alpha, swing >= 20 pp, random and shuffled swings
< 5 pp.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analyze import LP
from stats import mean_ci, roc_auc, softmax_rows

ALPHAS = [-2, -1, 0, 1, 2]
REPS = 1000


def swing(g, col="is_nota", dose=2):
    w = g[g.alpha.isin([-dose, dose])].pivot_table(index="question_index", columns="alpha", values=col)
    if not {-dose, dose} <= set(w.columns):
        return np.nan, (np.nan, np.nan)
    m, lo, hi = mean_ci((w[-dose] - w[dose]).dropna().to_numpy(), REPS)
    return m, (lo, hi)


def slope(g, y, family):
    if g[y].nunique() < 2 or g.alpha.nunique() < 2:  # no variation: coefficient undefined
        return np.nan, np.nan
    r = sm.GLM(g[y].astype(float), sm.add_constant(g.alpha.astype(float)), family=family).fit(
        cov_type="cluster", cov_kwds={"groups": g.question_index.to_numpy()})
    return r.params["alpha"], r.bse["alpha"]


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:.1f}"


def fmt_swing(s):
    return f"{pct(s[0])} [{pct(s[1][0])}, {pct(s[1][1])}]"


def fmt_slope(s):
    return "" if pd.isna(s[0]) else f"{s[0]:.3f} ({s[1]:.3f})"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]


def rates(g, col="is_nota"):
    by = g.groupby("alpha")[col].mean()
    return [pct(by.get(a)) for a in ALPHAS]


def by_subset(g, keep, dose=2):
    return swing(g[g.question_index.isin(keep)], dose=dose)


def gate_report(run, right, wrong, base_p1):
    df = load(run, "gate")
    p2, p1 = df[df.phase == 2], df[df.phase == 1]
    out = [f"## No-trace gate: Phase 2, {p2.question_index.nunique()} items", ""]
    rows, swings, monotone = [], {}, {}
    for (vec, L), g in p2.groupby(["vector", "layer"]):
        s = swing(g)
        by = g.groupby("alpha").is_nota.mean()
        if vec == "real":
            swings[L] = s[0]
            monotone[L] = bool(np.all(np.diff(by.reindex(ALPHAS).to_numpy()) <= 0))
        mass = g[g.alpha.isin([-2, 2])].groupby("alpha").digit_mass.mean()
        rows.append([vec, L, *rates(g), fmt_swing(s), fmt_slope(slope(g, "is_nota", sm.families.Binomial())),
                     pct(by_subset(g, right)[0]), pct(by_subset(g, wrong)[0]),
                     " / ".join(f"{mass.get(a, np.nan):.3f}" for a in (-2, 2))])
    out += table(["vector", "layer"] + [f"abstain % a={a:+d}" for a in ALPHAS] +
                 ["swing pp [95% CI]", "logit slope (SE)", "swing P1 right", "swing P1 wrong", "digit mass a=-2 / +2"],
                 rows)

    best = max(swings, key=swings.get)
    ctrl = {vec: swing(p2[(p2.vector == vec) & (p2.layer == best)])[0] for vec in ("random", "shuffled")}
    checks = dict(monotone=monotone[best], swing_ge_20pp=swings[best] >= 0.20,
                  controls_lt_5pp=all(abs(c) < 0.05 for c in ctrl.values()))
    verdict = "PASS" if all(checks.values()) else "FAIL"
    line = (f"L* = {best}: swing {pct(swings[best])} pp, random {pct(ctrl['random'])} pp, "
            f"shuffled {pct(ctrl['shuffled'])} pp; " + ", ".join(f"{k} {v}" for k, v in checks.items())
            + f" -> gate {verdict}")
    print(line)
    out += [line, ""]

    out += ["### Phase 1 accuracy under steering (same items)", ""]
    out += table(["layer", "unsteered %", "a=-2 %", "a=+2 %"],
                 [[L, pct(base_p1), *[pct(g[g.alpha == a].is_correct.mean()) for a in (-2, 2)]]
                  for L, g in p1.groupby("layer")])
    return out


def reason_report(run, right, wrong, harness, routes_csv=None):
    df = load(run, "reason")
    route0 = pd.read_csv(routes_csv).set_index("question_index").route.str.lower() if routes_csv else None
    out = []
    for T, dT in df.groupby("temperature"):
        base = dT[(dT.alpha == 0) & (dT.seed == 42)]
        out += [f"## Reasoning mode, T={T:g}, {dT.question_index.nunique()} items", ""]
        if len(base):
            by_p1 = [pct(base[base.question_index.isin(s)].is_nota.mean()) for s in (right, wrong)]
            routes = "" if route0 is None else ", routes " + ", ".join(
                f"{k} {v}" for k, v in route0[route0.index.isin(base.question_index)].value_counts().items())
            out += [f"Unsteered (alpha=0): abstention {pct(base.is_nota.mean())} %, P1 right {by_p1[0]} %, "
                    f"P1 wrong {by_p1[1]} %, median reasoning tokens {base.reasoning_tokens.median():.0f}, "
                    f"mean wait {base.wait_count.mean():.2f}, truncated {int(base.truncated.sum())}{routes}", ""]
            if harness is not None:
                h = harness[harness.question_index.isin(base.question_index)]
                out += [f"Harness run on the same items: abstention {pct(h.is_nota.mean())} %, median reasoning tokens "
                        f"{h.reasoning_tokens.median():.0f}, truncated {int(h.truncated.sum())}", ""]
        if route0 is not None:
            out += [f"By-route swings: routes from {Path(routes_csv).name}.", ""]
        rows = []
        for (pos, L, vec, seed), g in dT[dT.alpha != 0].groupby(["position_mode", "layer", "vector", "seed"]):
            d = int(g.alpha.abs().max())  # swing between -d and +d, the condition's largest dose pair
            g = pd.concat([base, g])
            med = g.groupby("alpha").reasoning_tokens.median()
            acc = g[g.is_nota == 0].groupby("alpha").is_correct.mean()
            g = g.assign(log_tokens=np.log1p(g.reasoning_tokens))
            by_route = [] if route0 is None else [f"{pct(by_subset(g, route0.index[route0 == r], d)[0])} (n={(route0 == r).sum()})"
                                                  for r in ("resolve", "judge")]
            rows.append([pos, L, f"{vec}" + ("" if seed == 42 else f" (seed {seed})"), d, " / ".join(pct(g[g.alpha == a].is_nota.mean()) for a in (-d, 0, d)),
                         fmt_swing(swing(g, dose=d)), fmt_slope(slope(g, "is_nota", sm.families.Binomial())),
                         pct(by_subset(g, right, d)[0]), pct(by_subset(g, wrong, d)[0]), *by_route,
                         " / ".join(f"{med.get(a, np.nan):.0f}" for a in (-d, 0, d)),
                         fmt_slope(slope(g, "log_tokens", sm.families.Gaussian())),
                         " / ".join(f"{g[g.alpha == a].wait_count.mean():.2f}" for a in (-d, 0, d)),
                         " / ".join(str(int(g[g.alpha == a].truncated.sum())) for a in (-d, 0, d)),
                         " / ".join(pct(acc.get(a)) for a in (-d, 0, d))])
        if "probe_layer" in dT and dT.probe_layer.notna().any():
            out += probe_table(dT, base)
        out += table(["position", "layer", "vector", "dose d", "abstain % a=-d / 0 / +d",
                      "swing pp (-d minus +d) [95% CI]", "logit slope (SE)", "swing P1 right", "swing P1 wrong"] +
                     ["swing resolve", "swing judge"] * (route0 is not None) +
                     ["median tokens a=-d / 0 / +d", "log-tokens slope (SE)", "mean wait a=-d / 0 / +d",
                      "truncated a=-d / 0 / +d", "accuracy among answered % a=-d / 0 / +d"], rows)
    return out


def probe_table(dT, base):
    """Manipulation check: probe score (residual at L' = L + 8 on its own unit vector) at (a) the last prompt token and
    (b) the position producing the first answer token; mean at each alpha, OLS slope on alpha (item-clustered SE),
    monotone non-decreasing in alpha. alpha = 0 rows carry every layer's score; each condition reads its L'."""
    rows = []
    for (pos, L, vec), g in dT[dT.alpha != 0].groupby(["position_mode", "layer", "vector"]):
        Lp = int(g.probe_layer.iloc[0])
        if Lp <= L:
            rows.append([pos, L, vec, Lp] + [f"uninformative (L' = {Lp} <= L)"] + [""] * 6)
            continue
        b0 = base.assign(**{c: base.get(f"{c}_L{Lp}", np.nan) for c in ("probe_prompt_end", "probe_answer_pos")})
        g = pd.concat([b0, g])
        cells = []
        for col in ("probe_prompt_end", "probe_answer_pos"):
            by = g.groupby("alpha")[col].mean().dropna()
            cells += [" / ".join("" if pd.isna(by.get(a)) else f"{by.get(a):.2f}" for a in ALPHAS),
                      fmt_slope(slope(g.dropna(subset=[col]), col, sm.families.Gaussian())),
                      "" if len(by) < 2 else bool(np.all(np.diff(by.to_numpy()) >= 0))]
        rows.append([pos, L, vec, Lp, *cells, int(g[g.alpha != 0].probe_answer_pos.notna().sum())])
    out = ["Manipulation check: probe score at layer L' = L + 8, means at alpha = " + " / ".join(f"{a:+d}" for a in ALPHAS), ""]
    return out + table(["position", "layer", "vector", "probe layer", "(a) prompt end", "(a) slope (SE)",
                        "(a) monotone", "(b) answer position", "(b) slope (SE)", "(b) monotone",
                        "(b) rows (steered)"], rows)


def load(run, stage):
    """Condition files, not <stage>_phases.csv: runs in parallel containers each concatenate only what they see."""
    df = pd.concat([pd.read_csv(f) for f in sorted((run / stage).glob("*.csv"))])
    if stage == "reason":
        df["seed"] = df["seed"].fillna(42).astype(int) if "seed" in df else 42
    return df


def validity_report(run):
    import torch
    v = torch.load(run / "vectors.pt")
    lo, hi = v["auroc_ci"]
    out = [f"## Pre-trace vector validity, L* = {v['L_star']} (5-fold CV within construction), {v['n_group']} per group",
           "", f"Eval AUROC high vs low at L*: {v['validity'][v['L_star']]['auroc']:.3f}, 95% CI [{lo:.3f}, {hi:.3f}] -> "
           f"{'VALID' if v['valid'] else 'NOT VALID'} (lower bound > 0.55)", ""]
    out += table(["layer", "CV AUROC (construction)", "eval AUROC high vs low", "eval AUROC high vs all mixed",
                  "Spearman with log(1 + s_pop)", "abstained - answered (SD)"],
                 [[L, *(f"{x[k]:.3f}" for k in ("cv_auroc", "auroc", "auroc_all_mixed", "spearman_pop", "abstain_d"))]
                  for L, x in v["validity"].items()])
    return out


def auroc_finite(y, score):
    keep = ~np.isnan(score)
    return roc_auc(y[keep], score[keep])


def trace_diag_report(run):
    """Is the pre-trace vector the same intervention along the trace? Per bucket (prompt end, trace quintiles, answer
    position) and layer, from bucket means of the unsteered traces: (i) relative steering strength scale_L / ||h_L||
    (per item, ||h|| averaged over the bucket's positions); (ii) signal on v_hat_L: AUROC of the projection, answered
    vs abstained (answered positive) and high vs low (high positive; low = mixed and Phase 1 correct), abstained -
    answered in SD units; (iii) bucket-specific direction d = mean(high) - mean(low): split-half AUROC (seed 0, built
    on one half, scored on the other, both ways averaged), cos(d, v_hat_L), cos(d, d at the prompt end)."""
    import torch
    run = Path(run)
    d = torch.load(run / "trace_diag.pt")
    items = pd.read_csv(run / "trace_diag_items.csv")
    buckets, layers = d["buckets"], d["layers"]
    vecs = torch.load(run / "vectors.pt")
    means = d["means"].float()  # (items, layers, buckets, hidden)
    answered = items.is_nota.to_numpy() == 0
    lab = np.array((items.label == "high") | ((items.label == "mixed") & (items.p1_correct == 1)))
    y = (items.label == "high").to_numpy()[lab]
    half = np.random.default_rng(0).permutation(lab.sum()) % 2
    cos = lambda a, b: float(torch.cosine_similarity(a, b, 0))
    out = [f"# Trace diagnostic: {run.name}, {d['condition']}, {len(items)} traces (no steering)", "",
           f"Trace tokens: median {items.n_trace_tokens.median():.0f}; answer position in "
           f"{sum(a is not None for a in d['answer_pos'])}; abstained {int((~answered).sum())}; labelled high "
           f"{int(y.sum())} / low {int((~y).sum())}", ""]

    rows = []
    for k, L in enumerate(layers):
        r = d["scale"][L] / d["bucket_norm"][:, k].numpy()  # (items, buckets)
        rows.append([L, f"{d['scale'][L]:.2f}"] + [
            f"{np.nanmedian(c):.4f} [{np.nanquantile(c, .25):.4f}, {np.nanquantile(c, .75):.4f}]" for c in r.T])
    out += ["## (i) Relative steering strength scale_L / ||h_L||, median [IQR] over items (pre-trace: 0.03)", ""]
    out += table(["layer", "scale_L"] + buckets, rows)

    rows2, rows3 = [], []
    for k, L in enumerate(layers):
        u = vecs["real"][L].float()
        d0 = means[lab, k, 0][y].mean(0) - means[lab, k, 0][~y].mean(0)
        for b, name in enumerate(buckets):
            x = means[:, k, b]
            p = (x @ u).numpy()
            ok = ~np.isnan(p)
            sd = (p[ok & ~answered].mean() - p[ok & answered].mean()) / p[ok].std()
            rows2.append([L, name, int(ok.sum()), f"{auroc_finite(answered, p):.3f}", f"{auroc_finite(y, p[lab]):.3f}",
                          f"{sd:.2f}"])
            xl = x[lab]
            keep = ~torch.isnan(xl).any(1).numpy()
            dirs = lambda m: xl[m & y].mean(0) - xl[m & ~y].mean(0)
            split = np.nanmean([auroc_finite(y[keep & (half != h)],
                                             (xl[keep & (half != h)] @ dirs(keep & (half == h))).numpy()) for h in (0, 1)])
            dk = dirs(keep)
            rows3.append([L, name, int(keep.sum()), f"{split:.3f}", f"{cos(dk, u):.3f}", f"{cos(dk, d0):.3f}"])
    out += ["## (ii) Signal on v_hat_L (projection of the bucket mean)", ""]
    out += table(["layer", "bucket", "n", "AUROC answered vs abstained", "AUROC high vs low",
                  "abstained - answered (SD)"], rows2)
    out += ["## (iii) Bucket-specific direction d = mean(high) - mean(low)", ""]
    out += table(["layer", "bucket", "n labelled", "split-half AUROC high vs low", "cos(d, v_hat)",
                  "cos(d, d prompt end)"], rows3)
    text = "\n".join(out)
    print(text)
    (run / "trace_diag.md").write_text(text)
    print(f"-> {run / 'trace_diag.md'}")


# ---- STEERING-STAGES-SPEC.md Steps 1 and 2 ---------------------------------------------------

def ed10(flips, sign):
    """Smallest |dose| of one sign at which >= 10% of items change decision vs alpha 0 (flips: alpha -> share),
    linear interpolation between tested doses (share 0 at alpha 0); NaN = not reached."""
    prev = (0, 0.0)
    for m, f in sorted((abs(a), f) for a, f in flips.items() if np.sign(a) == sign):
        if f >= 0.10:
            return prev[0] + (0.10 - prev[1]) * (m - prev[0]) / (f - prev[1])
        prev = (m, f)
    return np.nan


def dose_stats(g, base):
    """One (vector, layer) of Phase 2 rows plus the alpha = 0 rows `base`: abstention per dose, swing, logit slope,
    answer <-> abstain flips vs alpha 0 (both directions), ED10 per sign, Spearman(dose, abstention)."""
    from scipy.stats import spearmanr
    g = pd.concat([base, g[g.alpha != 0]])
    rate = g.groupby("alpha").is_nota.mean()
    w = g.pivot_table(index="question_index", columns="alpha", values="is_nota")
    up = {a: float(((w[0] == 0) & (w[a] == 1)).mean()) for a in w.columns if a != 0}  # answer -> abstain
    down = {a: float(((w[0] == 1) & (w[a] == 0)).mean()) for a in w.columns if a != 0}
    flips = {a: up[a] + down[a] for a in up}
    return dict(rate=rate, swing=swing(g), slope=slope(g, "is_nota", sm.families.Binomial()), up=up, down=down,
                ed10_neg=ed10(flips, -1), ed10_pos=ed10(flips, 1),
                rho=float(spearmanr(rate.index, rate.to_numpy()).statistic) if rate.nunique() > 1 else 0.0)


def fmt_ed(x):
    return "not reached" if pd.isna(x) else f"{x:.2f}"


def control_swings(p2, layer, names):
    return {v: swing(p2[(p2.vector == v) & (p2.layer == layer)])[0] for v in names}


def checks(st, rand, shuf, cap_change, mass):
    """The spec's four checks; rand: random swings, shuf: the label-shuffled swing (NaN: none built)."""
    return dict(dose_response=abs(st["rho"]) >= 0.9,
                specificity=st["swing"][0] - max(abs(x) for x in rand.values()) >= 0.05
                and (pd.isna(shuf) or abs(shuf) < 0.05),
                capability=cap_change <= 0.03, clean_readout=mass >= 0.95)


def calibrated_c(p1, tau):
    """Calibrated no-trace confidence in percent: max softmax(choice logprobs / tau)."""
    return 100 * softmax_rows(p1[LP].to_numpy() / tau).max(1)


def stages_report(run):
    """Step 1 for one gate --plan stages run."""
    import torch
    from scipy.special import expit
    vecs = torch.load(run / "vectors.pt")
    sel = json.loads((run / "gate_L_star.json").read_text())
    Ls = sel["L_star"]
    df = load(run, "gate")
    p2, p1 = df[df.phase == 2], df[df.phase == 1]
    nt = pd.read_csv(run / "notrace_phases.csv")
    nt1 = nt[(nt.phase == 1) & nt.question_index.isin(p2.question_index)]
    right, wrong = nt1.question_index[nt1.is_correct == 1], nt1.question_index[nt1.is_correct == 0]
    real = p2[(p2.vector == "real") & (p2.layer == Ls)]
    base = real[real.alpha == 0]
    st = dose_stats(real, base)
    alphas = sorted(st["rate"].index)
    out = [f"## {run.name}: no trace, L* = {Ls}, {base.question_index.nunique()} items", ""]
    out += table(["layer"] + [f"abstain % a={a:+d}" for a in (-2, -1, 1, 2)] + ["swing pp [95% CI]"],
                 [[L, *[pct(p2[(p2.vector == "real") & (p2.layer == L) & (p2.alpha == a)].is_nota.mean())
                        for a in (-2, -1, 1, 2)], fmt_swing(swing(p2[(p2.vector == "real") & (p2.layer == L)]))]
                  for L in sorted(int(L) for L in sel["swing"])])
    p1r = p1[(p1.vector == "real") & (p1.layer == Ls)]
    acc = p1r.groupby("alpha").is_correct.mean()
    out += table(["dose", "abstain %", "P1 accuracy %", "flip answer->abstain %", "flip abstain->answer %"],
                 [[f"{a:+d}", pct(st["rate"][a]), pct(acc.get(a)), pct(st["up"].get(a)), pct(st["down"].get(a))]
                  for a in alphas])
    rand = control_swings(p2, Ls, [f"random_{s}" for s in range(10)])
    shuf = control_swings(p2, Ls, ["shuffled"])["shuffled"]
    cap = max(abs(acc[a] - acc[0]) for a in acc.index if 0 < abs(a) <= 4)
    mass = min(g.digit_mass.mean() for _, g in df[df.layer == Ls].groupby(["phase", "vector", "alpha"]))
    ck = checks(st, rand, shuf, cap, mass)
    out += [f"swing {fmt_swing(st['swing'])} pp; logit slope per unit dose {fmt_slope(st['slope'])}; ED10 "
            f"negative {fmt_ed(st['ed10_neg'])}, positive {fmt_ed(st['ed10_pos'])}; selectivity: swing P1 right "
            f"{pct(by_subset(real, right)[0])}, P1 wrong {pct(by_subset(real, wrong)[0])} pp", "",
            f"checks: Spearman {st['rho']:.2f}; random swings max |.| {pct(max(abs(x) for x in rand.values()))} pp, "
            f"shuffled {pct(shuf)} pp; Phase 1 accuracy change max {pct(cap)} pp (|dose| <= 4); min mean digit mass "
            f"{mass:.3f} -> " + ", ".join(f"{k} {v}" for k, v in ck.items())
            + f" -> {'PASS' if all(ck.values()) else 'did not pass'}", ""]

    # policy check: P(abstain) = sigmoid(-(C - T50) / tau_p), fit on the eval items at alpha 0
    c0 = pd.Series(calibrated_c(p1r[p1r.alpha == 0], vecs["tau"]), index=p1r[p1r.alpha == 0].question_index)
    y0 = base.set_index("question_index").is_nota.reindex(c0.index)
    if y0.nunique() < 2:
        return out + ["policy check: no variation in abstention at alpha 0", ""]
    try:
        fit = sm.Logit(y0.astype(float).to_numpy(), sm.add_constant(c0.to_numpy())).fit(disp=0)
    except Exception as e:  # e.g. perfect separation on few items
        return out + [f"policy check: fit failed ({type(e).__name__})", ""]
    b0, b1 = fit.params[0], fit.params[1]
    pred = {a: float(expit(b0 + b1 * calibrated_c(p1r[p1r.alpha == a], vecs["tau"])).mean()) for a in acc.index}
    out += [f"policy check: T50 {-b0 / b1:.1f}, tau_p {-1 / b1:.2f} (C in %, tau {vecs['tau']:.2f} from Phase 0)", ""]
    out += table(["dose", "observed abstain %", "predicted abstain %", "observed change / predicted change"],
                 [[f"{a:+d}", pct(st["rate"].get(a)), pct(pred[a]),
                   "" if a == 0 or pred[a] == pred[0] else f"{(st['rate'][a] - st['rate'][0]) / (pred[a] - pred[0]):.2f}"]
                  for a in sorted(pred)])
    return out


def stages_main(runs):
    import torch
    runs = [Path(r) for r in runs]
    out = ["# Step 1: steering without a trace, by training stage", ""]
    for run in runs:
        out += stages_report(run)
    vecs = {r.name: torch.load(r / "vectors.pt") for r in runs}
    pairs = [(a, b) for i, a in enumerate(vecs) for b in list(vecs)[i + 1:]]
    if pairs:
        layers = sorted(set.intersection(*(set(v["layers"]) for v in vecs.values())))
        out += ["Cosine between V_paper of the runs, per layer", ""]
        out += table(["layer"] + [f"{a} / {b}" for a, b in pairs],
                     [[L, *[f"{torch.cosine_similarity(vecs[a]['real'][L], vecs[b]['real'][L], 0):.3f}" for a, b in pairs]]
                      for L in layers])
    return out


def p5_logodds_slope(g, base):
    """Mean change in log-odds of P(5) (softmax over digits 1-5) per unit dose: OLS through the origin of the change vs
    alpha 0 on alpha, pooled over items and doses."""
    def logodds(d):
        lp = d[[f"lp_{k}" for k in range(1, 6)]].to_numpy()
        p5 = np.exp(lp[:, 4] - np.logaddexp.reduce(lp, axis=1))
        return pd.Series(np.log(p5) - np.log1p(-p5), index=d.question_index)
    l0 = logodds(base)
    d = np.concatenate([logodds(x).to_numpy() - l0.reindex(x.question_index).to_numpy() for _, x in g.groupby("alpha")])
    a = np.concatenate([np.full(len(x), al) for al, x in g.groupby("alpha")])
    return float((a * d).sum() / (a * a).sum())


def decision_report(run, harness_root):
    """Step 2 for one decision run."""
    run = Path(run)
    df = load(run, "decision")
    best = json.loads((run / "decision_best_layers.json").read_text())
    base = {p: df[(df.vector == "none") & (df.phase == p)] for p in (1, 2)}
    p2 = df[(df.phase == 2) & (df.position_mode == "decision") & (df.vector != "none")]
    p1 = df[(df.phase == 1) & (df.vector != "none")]
    last8 = df[df.position_mode == "last8"]
    b2 = base[2].set_index("question_index")
    p1_right, p1_wrong = b2.index[b2.p1_correct == 1], b2.index[b2.p1_correct == 0]
    answered, abstained = b2.index[b2.decision != 5], b2.index[b2.decision == 5]
    params = run / "decision_params.json"
    labels = (Path(harness_root) / json.loads(params.read_text())["harness_tag"] / "trace_labels.csv"
              if params.exists() else None)
    routes = None
    if labels is not None and labels.exists():
        t = pd.read_csv(labels)
        routes = t[t.phase == 2].set_index("question_index").kind.str.lower()
        routes = routes[routes.index.isin(b2.index)]  # labelled abstentions among the eval items
    out = [f"## {run.name}: decision point, {len(b2)} Phase 2 items (unsteered abstention {pct((b2.decision == 5).mean())} "
           f"%), {len(base[1])} Phase 1", ""]
    randoms = [f"random_{s}" for s in range(10)]
    rows, verdicts = [], {}
    for v, L in best.items():
        g = p2[(p2.vector == v) & (p2.layer == L)]
        st = dose_stats(g, base[2])
        rand = control_swings(p2, L, randoms)
        shuf = control_swings(p2, L, [f"{v}_shuffled"])[f"{v}_shuffled"] if f"{v}_shuffled" in set(p2.vector) else np.nan
        c = p1[(p1.vector == v) & (p1.layer == L)]
        changed = c.assign(ch=c.decision != c.unsteered_decision).groupby("alpha").ch.mean()
        cap = max([changed[a] for a in changed.index if abs(a) <= 4] or [np.nan])
        mass = min([x.digit_mass.mean() for _, x in pd.concat([g, c, base[1], base[2]]).groupby(["phase", "alpha"])])
        ck = checks(st, rand, shuf, cap, mass)
        verdicts[v] = dict(st=st, ck=ck)
        out += [f"### {v}, best layer {L}", ""]
        alphas = sorted(st["rate"].index)
        out += table(["dose", "abstain %", "answer->abstain %", "abstain->answer %", "P1 answer digit changed %",
                      "abstain % (last 8 positions)"],
                     [[f"{a:+d}", pct(st["rate"][a]), pct(st["up"].get(a)), pct(st["down"].get(a)), pct(changed.get(a)),
                       pct(pd.concat([base[2], last8[last8.vector == v]]).groupby("alpha").is_nota.mean().get(a))]
                      for a in alphas])
        s8 = dose_stats(last8[last8.vector == v], base[2]) if (last8.vector == v).any() else None
        splits = [("unsteered answered", answered), ("unsteered abstained", abstained), ("P1 right", p1_right),
                  ("P1 wrong", p1_wrong)] + ([] if routes is None else
                                             [(f"route {r}", routes.index[routes == r]) for r in ("judge", "resolve", "mixed")])
        out += [f"swing {fmt_swing(st['swing'])} pp; log-odds change of P(5) per unit dose "
                f"{p5_logodds_slope(g, base[2]):.3f}; ED10 negative {fmt_ed(st['ed10_neg'])}, positive "
                f"{fmt_ed(st['ed10_pos'])}" + ("" if s8 is None else f"; last 8 positions: swing {fmt_swing(s8['swing'])}"
                f" pp, ED10 {fmt_ed(s8['ed10_neg'])} / {fmt_ed(s8['ed10_pos'])}"), "",
                "swing by split: " + "; ".join(f"{n} {pct(by_subset(g, keep)[0]) if len(keep) else ''} "
                                               f"(n={len(keep)})" for n, keep in splits), "",
                f"checks: Spearman {st['rho']:.2f}; random swings max |.| {pct(max(abs(x) for x in rand.values()))} pp, "
                f"shuffled {pct(shuf)} pp; P1 answer digit changed max {pct(cap)} % (|dose| <= 4); min mean digit mass "
                f"{mass:.3f} -> " + ", ".join(f"{k} {x}" for k, x in ck.items())
                + f" -> {'PASS' if all(ck.values()) else 'did not pass'}", ""]
        rows.append([v, L, fmt_swing(st["swing"]), fmt_ed(st["ed10_neg"]), fmt_ed(st["ed10_pos"]),
                     "PASS" if all(ck.values()) else "did not pass"])

    rand_ed = [min(dose_stats(g, base[2])[k] for k in ("ed10_neg", "ed10_pos"))
               for _, g in p2[p2.vector.isin(randoms)].groupby(["vector", "layer"])]
    ed = lambda v: np.nanmin([verdicts[v]["st"]["ed10_neg"], verdicts[v]["st"]["ed10_pos"], np.inf])
    if any(all(x["ck"].values()) and ed(v) <= 4 for v, x in verdicts.items()):
        reading = "reads confidence at the decision point"
    elif all(ed(v) > 8 for v in verdicts) and not any(x <= 8 for x in rand_ed if not pd.isna(x)):
        reading = "decision fixed by the trace"
    elif any(np.isfinite(ed(v)) and not x["ck"]["specificity"] for v, x in verdicts.items()):
        reading = "non-specific"
    else:
        reading = "none of the pre-set readings"
    out += table(["vector", "best layer", "swing pp [95% CI]", "ED10 -", "ED10 +", "four checks"], rows)
    out += [f"Pre-set reading: **{reading}**", ""]
    return out


def write_out(out, path):
    text = "\n".join(out)
    print(text)
    if path:
        Path(path).write_text(text)
        print(f"-> {path}")


def main(run, harness=None, routes=None):
    run = Path(run)
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    pretrace = (run / "pretrace_items.csv").exists()
    if pretrace:  # Phase 1 correctness of the harness run the labels came from
        p1 = pd.read_csv(run / "pretrace_items.csv")
    elif (run / "notrace_phases.csv").exists():
        p1 = pd.read_csv(run / "notrace_phases.csv")
        p1 = p1[p1.phase == 1]
    else:  # reasoning-only run on a harness run's eval items (e.g. a transferred vector): that run's Phase 1
        assert harness, f"{run.name}: no pretrace_items.csv or notrace_phases.csv; pass --harness"
        p1 = pd.read_csv(Path(harness) / "phases.csv")
        p1 = p1[p1.phase == 1]
    p1 = p1[p1.question_index.isin(evals)]
    right, wrong = p1.question_index[p1.is_correct == 1], p1.question_index[p1.is_correct == 0]
    out = [f"# Steering results: {run.name}", ""]
    if pretrace:
        out += validity_report(run)
    if (run / "gate").exists():
        out += gate_report(run, right, wrong, p1.is_correct.mean())
    if (run / "reason").exists():
        h = None
        if harness:
            h = pd.read_csv(Path(harness) / "phases.csv")
            h = h[h.phase == 2]
        out += reason_report(run, right, wrong, h, routes)
    (run / "STEERING-RESULTS.md").write_text("\n".join(out))
    print(f"-> {run / 'STEERING-RESULTS.md'}")


def step3_report(run, harness, dose=4):
    """STEERING-STAGES-SPEC Step 3 second part: per-condition table, swings, paired swing differences, same-answer share
    and cosines at the steered layer; the vector x position x seed conditions at +-dose against the shared seed-42
    alpha = 0."""
    import torch
    df = load(run, "reason")
    h = pd.read_csv(Path(harness) / "phases.csv")
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    p1 = h[(h.phase == 1) & h.question_index.isin(evals)].set_index("question_index").is_correct
    items = np.array(sorted(evals))
    right = np.isin(items, p1.index[p1 == 1])
    wide = lambda g, col: g.set_index("question_index")[col].reindex(items).to_numpy(float)
    base = df[(df.alpha == 0) & (df.seed == 42)]
    b_nota, b_ans = wide(base, "is_nota"), wide(base, "final_answer")
    keys = [k for k in df[df.alpha.abs() == dose].groupby(["vector", "position_mode", "seed"]).groups]
    cond = {(v, pos, sd, a): df[(df.vector == v) & (df.position_mode == pos) & (df.seed == sd) & (df.alpha == a)]
            for v, pos, sd in keys for a in (-dose, dose)}
    name = lambda v, pos, sd: f"{v}, {pos}" + ("" if sd == 42 else f", seed {sd}")
    rows1 = [["alpha = 0", *cond_cols(base, b_nota, b_ans, right, items, wide, first=True)]]
    for (v, pos, sd, a), g in cond.items():
        rows1.append([f"{name(v, pos, sd)}, alpha {a:+d}", *cond_cols(g, b_nota, b_ans, right, items, wide)])
    out = [f"## Step 3, second part: {run.name}, doses +-{dose}", "",
           "Per condition (right / wrong = harness Phase 1; flips and same answer against alpha = 0):", ""]
    out += table(["condition", "abstain %", "answered", "acc. answered %", "abstain % right / wrong",
                  "median / mean tokens", "mean wait", "truncated", "digit mass", "answer->abstain %",
                  "abstain->answer %", "same answer % (answered both)"], rows1)
    nota = {k: (wide(cond[(*k, -dose)], "is_nota"), wide(cond[(*k, dose)], "is_nota")) for k in keys}
    sw = lambda k, m=slice(None): nota[k][0][m] - nota[k][1][m]
    ci = lambda d: mean_ci(d, REPS)
    f = lambda t: f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    rows2 = [[name(*k), f(ci(sw(k))), f"{100 * sw(k, right).mean():.1f} / {100 * sw(k, ~right).mean():.1f}",
              f"{100 * ((nota[k][0] == 1) & (nota[k][1] == 0)).mean():.1f}",
              f"{100 * ((nota[k][0] == 0) & (nota[k][1] == 1)).mean():.1f}"] for k in keys]
    out += ["Swings (abstention at -dose minus +dose, paired bootstrap 95% CI over items, 1,000 resamples):", ""]
    out += table(["vector, positions, seed", "swing pp [95% CI]", "swing right / wrong pp",
                  f"abstain only at {-dose:+d} %", f"abstain only at {dose:+d} %"], rows2)
    ref = ("real", "think", 42)
    pairs = [(("real", "think", 43), ref), (ref, ("real", "start", 42)), (ref, ("real", "trace", 42)),
             (("real", "trace", 42), ("real", "start", 42))] + [(ref, (v, "think", 42))
                                                                for v in ("random_0", "random_1", "random_2", "shuffled")]
    rows3 = [[f"{name(*a_)} minus {name(*b_)}", f(ci(sw(a_) - sw(b_)))] for a_, b_ in pairs if a_ in nota and b_ in nota]
    out += ["Differences of swings (paired bootstrap 95% CI over items):", ""]
    out += table(["difference", "pp [95% CI]"], rows3)
    vecs = torch.load(run / "vectors.pt", weights_only=False)
    L = int(df[df.alpha != 0].layer.mode().iloc[0])  # the steered layer
    cos = [[v, f"{float(torch.cosine_similarity(vecs['real'][L], vecs[v][L], 0)):.4f}"]
           for v in ("random_0", "random_1", "random_2", "shuffled") if v in vecs]
    out += [f"Cosine at layer {L} with V_transfer:", ""] + table(["control", "cosine"], cos)
    return out


def cond_cols(g, b_nota, b_ans, right, items, wide, first=False):
    nota, ans, acc = wide(g, "is_nota"), wide(g, "final_answer"), wide(g, "is_correct")
    answered = nota == 0
    both = answered & (b_nota == 0)
    return [f"{100 * nota.mean():.1f}", int(answered.sum()), f"{100 * acc[answered].mean():.1f}",
            f"{100 * nota[right].mean():.1f} / {100 * nota[~right].mean():.1f}",
            f"{g.reasoning_tokens.median():.0f} / {g.reasoning_tokens.mean():.0f}", f"{g.wait_count.mean():.2f}",
            int(g.truncated.sum()), f"{g.digit_mass.mean():.3f}",
            "" if first else f"{100 * ((b_nota == 0) & (nota == 1)).mean():.1f}",
            "" if first else f"{100 * ((b_nota == 1) & (nota == 0)).mean():.1f}",
            "" if first else f"{100 * (ans[both] == b_ans[both]).mean():.1f}"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--harness", default=None)
    ap.add_argument("--routes", default=None, help="csv: question_index, route (resolve/judge/mixed)")
    ap.add_argument("--trace-diag", action="store_true", help="report on the trace_diag stage only")
    ap.add_argument("--stages", nargs="+", help="gate --plan stages runs (Step 1)")
    ap.add_argument("--decision", nargs="+", help="decision runs (Step 2)")
    ap.add_argument("--harness-root", default=str(Path(__file__).parent / "results"),
                    help="where the decision runs' harness runs (trace_labels.csv) live")
    ap.add_argument("--out", default=None, help="also write the Step 1 / 2 tables here")
    ap.add_argument("--step3", action="store_true", help="Step 3 second-part tables for RUN (needs --harness)")
    a = ap.parse_args()
    if a.step3:
        write_out(step3_report(Path(a.run), a.harness), a.out)
    elif a.stages or a.decision:
        out = (stages_main(a.stages) if a.stages else []) + sum((decision_report(r, a.harness_root)
                                                                 for r in a.decision or []), [])
        write_out(out, a.out)
    elif a.trace_diag:
        trace_diag_report(a.run)
    else:
        main(a.run, a.harness, a.routes)
