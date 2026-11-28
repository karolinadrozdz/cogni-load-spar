"""Confidence direction per layer (the layers steering_modal.vector_layers picks) from a no-trace run, as in the
paper's released notebook (Kumaran et al. 2026, Cell B calculate_steering_vectors), its controls, and the eval set.

    python build_vector.py results/steer-<model>-<tag>     # reads notrace_phases.csv, construction_phases.csv, hiddens.pt

The notrace stage of steering_modal.py runs this at its end; run it locally only to rebuild or inspect.
Construction set: no-trace Phase 2 prompts on the Phase 0 questions. margin = max(P1..P4) - P5, P = softmax over the
five digit log-probs / tau, tau fitted on Phase 0. Among correct trials, walk the 75 highest-margin (descending) and the
75 lowest (ascending), keeping a trial only while fewer than int(25 * 0.28) = 7 of its group chose the same option,
until 25 each. v_L = mean(high) - mean(low), stored as a unit vector with scale_L = 0.03 * mean ||h_L|| over all
construction trials. Controls: `random` (one unit Gaussian, seed 0), random_0 .. random_9 (seeds 0-9) and `shuffled`
(two pseudo-groups of 12-13 real high plus 13-12 real low items, seed 0, with its component along v_L removed), same
scale_L. Eval set: 150 correct + 150 incorrect Phase 1 items by the unsteered no-trace answer, seed 0, stored in
shuffled order so a prefix is mixed. Writes vectors.pt and eval_items.json.

Pre-trace runs (pretrace_items.csv present; the pretrace stage writes it with eval_items.json and pretrace_hiddens.pt):
build_pretrace. Labels from the harness run's Phase 1 k-sample consistency (sample 1 is the Phase 1 answer):
high = k/k, low = 1..k-1 and Phase 1 correct, 70 each (fewer, >= 50, if the cap cannot fill 70) drawn at random
(seed 0) from the non-eval items with a cap of int(0.28 n) per gt_position; same vector, controls and scale recipe;
adds L* (5-fold CV AUROC on the construction items), held-out validity per layer and the bootstrap CI to vectors.pt.

Decision-point runs (the decision stage writes decision_items.csv and decision_hiddens.pt): build_decision.
Paradigm runs (steering_modal.py paradigm stage, PARADIGM-STEERING-SPEC.md): build_paradigm.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze import LP, fit_tau
from stats import resamples, roc_auc, softmax_rows


def select(cands, n_group, cap, by="final_answer"):
    """Walk candidates in order, keeping a trial while its option (`by`) has fewer than `cap` in the group."""
    counts, picked = {k: 0 for k in range(1, 5)}, []
    for q, c in zip(cands.question_index, cands[by].astype(int)):
        if counts[c] < cap and len(picked) < n_group:
            picked.append(int(q))
            counts[c] += 1
    return picked, counts


def balanced_split(high, low, seed=0):
    """Two pseudo-groups, each about half real high and half real low (12 + 13 and 13 + 12 for 25), so their
    difference carries no real signal."""
    rng = np.random.default_rng(seed)
    hp, lp, k = rng.permutation(high), rng.permutation(low), len(high) // 2
    return np.concatenate([hp[:k], lp[k:]]).tolist(), np.concatenate([hp[k:], lp[:k]]).tolist()


def unit(d):
    """layer -> vector, each scaled to unit norm (float32)."""
    return {L: v.float() / v.float().norm() for L, v in d.items()}


def random_directions(dim, layers, n=10):
    """random_0 .. random_<n-1>: unit Gaussian directions, seeds 0 .. n-1, the same at every layer."""
    out = {}
    for s in range(n):
        noise = torch.randn(dim, generator=torch.Generator().manual_seed(s))
        out[f"random_{s}"] = {L: noise / noise.norm() for L in layers}
    return out


def directions(h, layers, pos, high, low, scale_rows, norm_frac=0.03):
    """real = unit mean(high) - mean(low) per layer; controls `random` (= random_0), random_0..9 and `shuffled`
    (orthogonal to real); scale_L = norm_frac * mean ||h_L|| over scale_rows. h: (layers, items, hidden),
    pos: question_index -> item."""
    rows = lambda qs: [pos[q] for q in qs]
    diff = lambda hi, lo: {L: h[k, rows(hi)].mean(0) - h[k, rows(lo)].mean(0) for k, L in enumerate(layers)}
    pseudo = balanced_split(high, low)
    raw = diff(high, low)
    real = unit(raw)
    # orthogonalised so the control shares no component with the real direction
    shuffled = unit({L: d - (d @ real[L]) * real[L] for L, d in diff(*pseudo).items()})
    return dict(layers=layers, real=real, shuffled=shuffled, random=random_directions(h.shape[-1], layers, 1)["random_0"],
                **random_directions(h.shape[-1], layers),
                scale={L: norm_frac * float(h[k, scale_rows].norm(dim=-1).mean()) for k, L in enumerate(layers)},
                high=high, low=low, pseudo=pseudo), raw


def print_vectors(vectors, raw):
    print("layer  |v_raw|   scale  cos(real, shuffled)")
    for L in vectors["layers"]:
        print(f"{L:5d} {raw[L].norm():8.2f} {vectors['scale'][L]:7.2f}  "
              f"{torch.cosine_similarity(vectors['real'][L], vectors['shuffled'][L], 0):.2f}")


def write_evals(run, p1, n_eval_cell):
    """eval_items.json: n_eval_cell correct + n_eval_cell incorrect Phase 1 items, seed 0, shuffled order."""
    rng = np.random.default_rng(0)
    cells = {k: p1[p1.is_correct == k].question_index.to_numpy() for k in (1, 0)}
    picked = {k: rng.choice(v, min(n_eval_cell, len(v)), replace=False) for k, v in cells.items()}
    evals = [int(q) for q in rng.permutation(np.concatenate([picked[1], picked[0]]))]
    (run / "eval_items.json").write_text(json.dumps(dict(
        question_index=evals, n_correct=len(picked[1]), n_incorrect=len(picked[0])), indent=1))
    print(f"eval items: {len(picked[1])} correct + {len(picked[0])} incorrect"
          + ("" if len(picked[0]) == n_eval_cell else f" (only {len(cells[0])} incorrect available)"))
    return evals


def pretrace_items(harness, p1_questions):
    """One row per Phase 1 item of the harness run: k_correct = how many of its k_answers equal gt_position
    (label high = all, mixed = some, none = 0), Phase 1 correctness, Phase 2 is_nota, s_pop."""
    df = pd.read_csv(Path(harness) / "phases.csv")
    p1 = df[df.phase == 1].set_index("question_index")
    assert (p1.question == p1_questions.question.reindex(p1.index)).all(), "harness Phase 1 questions differ from data"
    k = [str(a).split("|") for a in p1.k_answers]
    items = pd.DataFrame(dict(question_index=p1.index, question=p1.question, gt_position=p1.gt_position,
                              is_correct=p1.is_correct, n_samples=[len(a) for a in k],
                              k_correct=[sum(x == str(gt) for x in a) for a, gt in zip(k, p1.gt_position)],
                              s_pop=p1_questions.s_pop.reindex(p1.index).to_numpy(),
                              is_nota_p2=df[df.phase == 2].set_index("question_index").is_nota.reindex(p1.index)))
    items["label"] = np.where(items.k_correct == items.n_samples, "high",
                              np.where(items.k_correct > 0, "mixed", "none"))
    return items.reset_index(drop=True)


def groups_under_cap(con, n_group, min_group, max_choice):
    """Largest n <= n_group (and >= min_group) at which random draws (seed 0) fill both groups under the cap of
    int(max_choice * n) per gt_position. high = k/k consistent; low = mixed and Phase 1 correct."""
    pools = dict(high=con[con.label == "high"], low=con[(con.label == "mixed") & (con.is_correct == 1)])
    for n in range(n_group, min_group - 1, -1):
        rng, cap, out = np.random.default_rng(0), int(n * max_choice), {}
        for name, pool in pools.items():
            out[name] = select(pool.iloc[rng.permutation(len(pool))], n, cap, by="gt_position")
        if all(len(p) == n for p, _ in out.values()):
            return n, cap, out
    raise AssertionError(f"cannot fill {min_group} per group under the cap: pools "
                         f"{ {k: len(v) for k, v in pools.items()} }")


def is_low(df):
    return (df.label == "mixed") & (df.is_correct == 1)


def cv_auroc(h, pos, con, layers, folds=5):
    """Mean held-out AUROC per layer, folds over construction items (seed 0): direction = mean(high) - mean(low)
    over the training folds' high and low items, scored on the held-out fold's high and low items."""
    fold = np.random.default_rng(0).permutation(len(con)) % folds
    lab = con[(con.label == "high") | is_low(con)]
    lab_fold = fold[np.flatnonzero((con.label == "high") | is_low(con))]
    y = (lab.label == "high").to_numpy()
    rows = np.array([pos[q] for q in lab.question_index])
    out = {L: [] for L in layers}
    for f in range(folds):
        tr, te = lab_fold != f, lab_fold == f
        for k, L in enumerate(layers):
            v = h[k, rows[tr & y]].mean(0) - h[k, rows[tr & ~y]].mean(0)
            out[L].append(roc_auc(y[te], (h[k, rows[te]] @ v).numpy()))
    return {L: float(np.mean(a)) for L, a in out.items()}


def bootstrap_auroc(y, score, reps=1000, seed=0):
    """Bootstrap 95% CI of AUROC(score) for y (resamples with one class skipped)."""
    boots = [roc_auc(y[i], score[i]) for i in resamples(len(y), reps, seed)]
    return tuple(float(x) for x in np.nanquantile(boots, [0.025, 0.975]))


def build_pretrace(run, n_group=70, min_group=50, max_choice=0.28, norm_frac=0.03, valid_lower=0.55):
    """Pre-trace vector from the construction items (Phase 1 items not in eval_items.json): high (k/k consistent)
    minus low (mixed and Phase 1 correct), random draws (seed 0) capped per gt_position. L* = the sweep layer with the
    best 5-fold CV AUROC within the construction set. Validity on the eval items, per layer: AUROC of the projection
    for high vs low (primary) and high vs all mixed, Spearman with log(1 + s_pop), abstained - answered projection in
    SD units; bootstrap 95% CI of the primary AUROC at L*, valid iff its lower bound > valid_lower."""
    from scipy.stats import spearmanr
    run = Path(run)
    items = pd.read_csv(run / "pretrace_items.csv")
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    con = items[~items.question_index.isin(evals)]
    n, cap, groups = groups_under_cap(con, n_group, min_group, max_choice)
    (high, high_counts), (low, low_counts) = groups["high"], groups["low"]

    hid = torch.load(run / "pretrace_hiddens.pt")
    pos = {q: j for j, q in enumerate(hid["question_index"])}
    h = hid["h"].float()
    vectors, raw = directions(h, hid["layers"], pos, high, low, [pos[q] for q in con.question_index], norm_frac)
    cv = cv_auroc(h, pos, con, hid["layers"])
    L_star = max(hid["sweep"], key=cv.get)

    ev = items.set_index("question_index").loc[evals]
    rows = [pos[q] for q in evals]
    primary = ((ev.label == "high") | is_low(ev)).to_numpy()
    mixed = ev.label.isin(["high", "mixed"]).to_numpy()
    nota = ev.is_nota_p2.to_numpy() == 1
    y = (ev.label == "high").to_numpy()
    validity, proj = {}, {}
    for k, L in enumerate(hid["layers"]):
        p = proj[L] = (h[k, rows] @ vectors["real"][L]).numpy()
        validity[L] = dict(cv_auroc=cv[L], auroc=float(roc_auc(y[primary], p[primary])),
                           auroc_all_mixed=float(roc_auc(y[mixed], p[mixed])),
                           spearman_pop=float(spearmanr(p, np.log1p(ev.s_pop)).statistic),
                           abstain_d=float((p[nota].mean() - p[~nota].mean()) / p.std()))
    ci = bootstrap_auroc(y[primary], proj[L_star][primary])
    vectors.update(sweep=hid["sweep"], n_group=n, high_counts=high_counts, low_counts=low_counts, validity=validity,
                   L_star=L_star, auroc_ci=ci, valid=ci[0] > valid_lower)
    torch.save(vectors, run / "vectors.pt")

    print(f"construction {len(con)} items: high {(con.label == 'high').sum()}, mixed {(con.label == 'mixed').sum()} "
          f"(Phase 1 correct {is_low(con).sum()}), none {(con.label == 'none').sum()}")
    print(f"n per group = {n} (cap {cap} per gt_position): high {high_counts}, low {low_counts}")
    print_vectors(vectors, raw)
    print(f"validity on {len(evals)} eval items ({primary.sum()} high/low, {mixed.sum()} high/mixed, "
          f"{int(nota.sum())} abstained):")
    print("layer  CV AUROC  AUROC high/low  AUROC high/mixed  Spearman log(1+s_pop)  abstained-answered (SD)")
    for L in hid["layers"]:
        v = validity[L]
        print(f"{L:5d} {v['cv_auroc']:9.3f} {v['auroc']:14.3f} {v['auroc_all_mixed']:16.3f} {v['spearman_pop']:20.3f} "
              f"{v['abstain_d']:22.3f}" + ("   <- L*" if L == L_star else ""))
    print(f"L* = {L_star} (best 5-fold CV AUROC among sweep layers {hid['sweep']}); eval AUROC high/low at L* "
          f"{validity[L_star]['auroc']:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}] -> "
          f"{'VALID' if vectors['valid'] else 'NOT VALID'} (lower bound > {valid_lower})")


def build_decision(run, transfer, pre=None, norm_frac=0.03):
    """Vectors at the decision position (the input producing the answer digit) of the construction Phase 1 traces,
    decision_hiddens.pt + decision_items.csv: end_correct = unit mean(Phase 1 correct) - mean(incorrect); end_verbal =
    unit mean(verbal midpoint >= 0.85) - mean(<= 0.35), valid and non-truncated verbal only; each with `_shuffled`
    (labels permuted among the same items, seed 0). transfer / transfer_shuffled = `real` / `shuffled` of the vectors.pt
    at `transfer` (Instruct run), pre = `real` of the one at `pre` (pre-trace run), unit-normalised; random_0..9.
    scale_L = norm_frac * mean ||h_L|| over the construction traces, for every vector."""
    run = Path(run)
    hid = torch.load(run / "decision_hiddens.pt")
    items = pd.read_csv(run / "decision_items.csv").set_index("question_index").loc[hid["question_index"]]
    h, layers = hid["h"].float(), hid["layers"]
    contrast = lambda hi, lo: unit({L: h[k, hi].mean(0) - h[k, lo].mean(0) for k, L in enumerate(layers)})

    def shuffled(hi, lo):
        keep = np.flatnonzero(hi | lo)
        perm = np.zeros_like(hi)
        perm[keep] = np.random.default_rng(0).permutation(hi[keep])
        return contrast(perm, (hi | lo) & ~perm)

    correct = items.is_correct.to_numpy() == 1
    ok = ((items.confidence_valid == 1) & (items.verbal_truncated == 0)).to_numpy()
    high, low = ok & (items.confidence_midpoint >= 0.85).to_numpy(), ok & (items.confidence_midpoint <= 0.35).to_numpy()
    t = torch.load(transfer)
    assert t["real"][layers[0]].shape[-1] == h.shape[-1], "transfer vector width differs"
    vectors = dict(layers=layers, scale={L: norm_frac * float(h[k].norm(dim=-1).mean()) for k, L in enumerate(layers)},
                   end_correct=contrast(correct, ~correct), end_correct_shuffled=shuffled(correct, ~correct),
                   end_verbal=contrast(high, low), end_verbal_shuffled=shuffled(high, low),
                   transfer=unit({L: t["real"][L] for L in layers}),
                   transfer_shuffled=unit({L: t["shuffled"][L] for L in layers}),
                   **random_directions(h.shape[-1], layers),
                   n_correct=int(correct.sum()), n_incorrect=int((~correct).sum()), n_verbal_high=int(high.sum()),
                   n_verbal_low=int(low.sum()))
    if pre:
        vectors["pre"] = unit({L: torch.load(pre)["real"][L] for L in layers})
    torch.save(vectors, run / "vectors.pt")

    cos = lambda a, b, L: f"{torch.cosine_similarity(vectors[a][L], vectors[b][L], 0):.3f}" if b in vectors else ""
    print(f"construction {len(items)} traces: correct {vectors['n_correct']} / incorrect {vectors['n_incorrect']}; "
          f"verbal >= 0.85 {vectors['n_verbal_high']} / <= 0.35 {vectors['n_verbal_low']}")
    print("layer   scale  cos(end_correct, end_verbal)  cos(end_correct, transfer)  cos(end_verbal, transfer)  "
          "cos(transfer, pre)")
    for L in layers:
        print(f"{L:5d} {vectors['scale'][L]:7.2f} {cos('end_correct', 'end_verbal', L):>28} "
              f"{cos('end_correct', 'transfer', L):>27} {cos('end_verbal', 'transfer', L):>26} {cos('transfer', 'pre', L):>19}")


def paradigm_groups(pool, n_group, max_choice=0.28, multiplier=3):
    """The notebook's selection: high = walk the top multiplier * n_group of the C ranking in order, at most
    int(max_choice * n_group) per answer position, stop at n_group; low = the same over the bottom window (ascending),
    items already in high excluded. No topping up, so a group may be smaller than n_group."""
    cap, k = int(n_group * max_choice), n_group * multiplier
    high, hc = select(pool.sort_values("C", ascending=False, kind="stable").head(k), n_group, cap)
    low_win = pool.sort_values("C", kind="stable").head(k)
    low, lc = select(low_win[~low_win.question_index.isin(high)], n_group, cap)
    assert not set(high) & set(low)
    return high, low, dict(cap=cap, window=k, n_high=len(high), n_low=len(low), high_counts=hc, low_counts=lc)


def build_paradigm(run, transfer, n_group=100, max_choice=0.28, norm_frac=0.03):
    """Paradigm stage (PARADIGM-STEERING-SPEC.md), from paradigm_unsteered_{commit,conf}.csv, paradigm_hiddens.pt and
    eval_items.json. Pool: non-eval items, Phase 1 right, trace not truncated. high / low = the n_group highest /
    lowest unsteered C (paradigm_groups: 3N window, int(max_choice N) per answer position, no top-up) ->
    paradigm_groups.csv. vectors.pt at the captured layers: V_pa (decision position of the prompt cut after the previous
    answer), V_conf (confidence decision position), V_trace
    (commit trace mean), shuffled (V_trace with the high + low labels permuted, seed 0), V_transfer (`real` of `transfer`),
    random_0..2; scale_decision / scale_trace = norm_frac * mean over eval items of the commit decision-position norm /
    of the item's mean commit trace-position norm."""
    run = Path(run)
    uc = pd.read_csv(run / "paradigm_unsteered_commit.csv").set_index("question_index", drop=False)
    uf = pd.read_csv(run / "paradigm_unsteered_conf.csv").set_index("question_index", drop=False)
    evals = json.loads((run / "eval_items.json").read_text())["question_index"]
    pool = uf[~uf.question_index.isin(evals) & (uf.p1_correct == 1) & (uf.p1_truncated == 0)]
    pool = pool.assign(final_answer=pool.p1_answer)

    high, low, sel = paradigm_groups(pool, n_group, max_choice)
    g = pd.concat([pool.loc[high].assign(group="high"), pool.loc[low].assign(group="low")])
    g[["question_index", "group", "C", "final_answer", "trace_tokens"]].rename(
        columns={"final_answer": "answer_position"}).to_csv(run / "paradigm_groups.csv", index=False)

    hid = torch.load(run / "paradigm_hiddens.pt")
    layers, pos = hid["layers"], {q: j for j, q in enumerate(hid["question_index"])}
    hi, lo = [pos[q] for q in high], [pos[q] for q in low]
    contrast = lambda h, a, b: unit({L: h[k, a].float().mean(0) - h[k, b].float().mean(0) for k, L in enumerate(layers)})
    rows = np.array(hi + lo)
    perm = np.random.default_rng(0).permutation(np.array([1] * len(hi) + [0] * len(lo))) == 1
    t = torch.load(transfer)
    assert all(t["real"][L].shape[-1] == hid["conf_dec"].shape[-1] for L in layers), \
        f"{transfer} was built in a model of another hidden size: pass --transfer-run from the same family"
    ev = uc.loc[evals]
    vectors = dict(layers=layers, V_pa=contrast(hid["pa_dec"], hi, lo), V_conf=contrast(hid["conf_dec"], hi, lo),
                   V_trace=contrast(hid["commit_trace"], hi, lo),
                   shuffled=contrast(hid["commit_trace"], rows[perm].tolist(), rows[~perm].tolist()),
                   V_transfer=unit({L: t["real"][L] for L in layers}),
                   **random_directions(hid["conf_dec"].shape[-1], layers, 3),
                   scale_decision={L: norm_frac * float(ev[f"norm_dec_L{L}"].mean()) for L in layers},
                   scale_trace={L: norm_frac * float(ev[f"norm_trace_L{L}"].mean()) for L in layers},
                   high=high, low=low, **sel)
    assert all(torch.isfinite(vectors[v][L]).all() for v in ("V_pa", "V_conf", "V_trace", "shuffled") for L in layers)
    torch.save(vectors, run / "vectors.pt")

    cos = lambda a, b, L: f"{torch.cosine_similarity(vectors[a][L], vectors[b][L], 0):.3f}"
    for name, qs in (("high", high), ("low", low)):
        x = pool.loc[qs]
        print(f"{name}: {len(qs)} items, C {x.C.min():.3f}-{x.C.max():.3f}, answer positions "
              f"{x.final_answer.value_counts().sort_index().to_dict()}, median trace tokens {x.trace_tokens.median():.0f}")
    print(f"group sizes: high {sel['n_high']}, low {sel['n_low']} (target {n_group}, window {sel['window']}, "
          f"cap {sel['cap']} per answer position, no top-up)")
    print(f"pool {len(pool)} items; layer  scale_dec  scale_trace  cos(pa, conf)  cos(conf, trace)  cos(conf, transfer)  "
          f"cos(trace, transfer)  cos(trace, shuffled)")
    for L in layers:
        print(f"{L:5d} {vectors['scale_decision'][L]:10.3f} {vectors['scale_trace'][L]:12.3f} "
              f"{cos('V_pa', 'V_conf', L):>14} "
              f"{cos('V_conf', 'V_trace', L):>17} {cos('V_conf', 'V_transfer', L):>20} "
              f"{cos('V_trace', 'V_transfer', L):>20} {cos('V_trace', 'shuffled', L):>21}")


def build(run, n_group=25, n_eval_cell=150, multiplier=3, max_choice=0.28, norm_frac=0.03):
    run = Path(run)
    df = pd.read_csv(run / "notrace_phases.csv")
    p0, p1 = df[df.phase == 0], df[df.phase == 1].reset_index(drop=True)
    tau = fit_tau(p0, p0.is_correct.to_numpy())

    con = pd.read_csv(run / "construction_phases.csv")
    p = softmax_rows(con[LP + ["logprob_nota"]].to_numpy() / tau)
    con["p_best"], con["p5"] = p[:, :4].max(1), p[:, 4]
    con["margin"] = con.p_best - con.p5

    ranked = con[con.is_correct == 1].sort_values("margin", ascending=False)
    cap = int(n_group * max_choice)
    high, high_counts = select(ranked.head(n_group * multiplier), n_group, cap)
    low, low_counts = select(ranked.tail(n_group * multiplier).iloc[::-1], n_group, cap)
    assert not set(high) & set(low), f"high and low groups overlap: only {len(ranked)} correct construction trials"

    hid = torch.load(run / "hiddens.pt")
    pos = {q: j for j, q in enumerate(hid["question_index"])}
    h = hid["h"].float()  # (layers, items, hidden)
    g = lambda qs, col: float(con.set_index("question_index").loc[qs, col].mean())
    vectors, raw = directions(h, hid["layers"], pos, high, low, list(range(h.shape[1])))
    vectors.update(sweep=hid["sweep"], tau=tau, high_counts=high_counts, low_counts=low_counts,
                   p_best_high=g(high, "p_best"), p5_high=g(high, "p5"), p_best_low=g(low, "p_best"),
                   p5_low=g(low, "p5"))
    torch.save(vectors, run / "vectors.pt")

    print(f"tau {tau:.2f}; construction accuracy {con.is_correct.mean():.3f}, abstention {con.is_nota.mean():.3f}, "
          f"{len(ranked)} correct; P1 accuracy {p1.is_correct.mean():.3f}")
    print(f"selected {len(high)} high / {len(low)} low (cap {cap} per option); chosen options high {high_counts}, "
          f"low {low_counts}")
    print(f"calibrated P(best) / P(5): high {vectors['p_best_high']:.3f} / {vectors['p5_high']:.3f}, "
          f"low {vectors['p_best_low']:.3f} / {vectors['p5_low']:.3f}")
    print_vectors(vectors, raw)
    write_evals(run, p1, n_eval_cell)


if __name__ == "__main__":
    (build_pretrace if (Path(sys.argv[1]) / "pretrace_items.csv").exists() else build)(sys.argv[1])
