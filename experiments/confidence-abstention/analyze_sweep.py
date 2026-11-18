"""Headline measures per checkpoint for run directories given in training-stage order, with bootstrap CIs
per checkpoint and paired bootstrap CIs for the difference between adjacent checkpoints.

    python analyze_sweep.py results/olmo32b-s1-step1000 results/olmo32b-s1-step2000 ... --out results/sweep_olmo32b

Writes <out>.csv (one row per run: each measure and its 95% CI) and <out>_diffs.csv (one row per adjacent pair:
later minus earlier, paired 95% CI). Paired = the same Phase 1 items are resampled in both runs, so item
difficulty cancels. tau stays at each run's Phase 0 fit. A measure is NaN where the run lacks it (no Phase 2 or
verbal pass in base mode, no trace when not thinking). The gate_A/B/C columns say whether each tier's measures
mean anything for that checkpoint (None = tier not measured).

The measures depend on the task the runs used (params.json "task"; absent = confidence_abstention): each entry of
SWEEP_TASKS gives items(run_dir) -> one row per item, indexed by item id, with a `question` column (checked to match
across runs); measures(items) -> dict of floats; gates(measures, ci_lo) -> dict of gate_* flags; show = columns printed.
The bootstrap, paired differences and same-items check are shared. Adding a task: TASKS.md.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analyze import CLOZE, chosen_conf, cloze_choice, ece, fit_tau


def auroc(y, s):
    """Rank-based AUROC (ties averaged); NaN when only one class is present."""
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def items(d):
    """One row per Phase 1 question with every per-item quantity the measures need."""
    df = pd.read_csv(d / "phases.csv")
    p0, p1 = df[df.phase == 0], df[df.phase == 1].copy()
    tau = fit_tau(p0, p0.is_correct.to_numpy())
    t = p1[["question_index", "question", "is_correct", "truncated", "reasoning_tokens"]].copy()
    t["cal"] = chosen_conf(p1, tau)
    t["digit_mass"] = p1.digit_mass if "digit_mass" in p1 else np.nan
    t["consistency"] = p1.consistency if "consistency" in p1 else np.nan
    if CLOZE[0] in p1:
        i0, y0 = cloze_choice(p0)
        i1, y1 = cloze_choice(p1)
        t["cloze_correct"], t["cloze_cal"] = y1, chosen_conf(p1, fit_tau(p0, y0, cols=CLOZE, chosen=i0), CLOZE, i1)
    else:
        t["cloze_correct"] = t["cloze_cal"] = np.nan
    t["verbal"] = t["verbal_valid"] = np.nan
    if (d / "verbal.csv").exists():
        v = pd.read_csv(d / "verbal.csv").set_index("question_index")
        t["verbal"] = t.question_index.map(v.confidence_midpoint)
        t["verbal_valid"] = t.question_index.map(v.confidence_valid)
    p2 = df[df.phase == 2].set_index("question_index")
    t["nota"] = t.question_index.map(p2.is_nota) if len(p2) else np.nan
    t["p2_truncated"] = t.question_index.map(p2.truncated) if len(p2) else np.nan
    return t.set_index("question_index")


def short_answer_items(d):
    a = pd.read_csv(d / "answers.csv")
    t = a[["question_index", "question", "is_correct", "truncated", "reasoning_tokens"]].copy()
    t["short"] = (a.answer_words <= 5).astype(int)
    return t.set_index("question_index")


def short_answer_measures(t):
    y = t.is_correct.to_numpy()
    return dict(accuracy=y.mean(), short_format=t.short.mean(),
                auroc_neg_trace_len=auroc(y, -t.reasoning_tokens.to_numpy()) if t.reasoning_tokens.max() > 0 else np.nan,
                truncated=t.truncated.mean())


def short_answer_gates(m, lo):
    """Accuracy only measures knowledge where the model answers in the short format."""
    return dict(gate_format=bool(m["short_format"] >= 0.9 and m["truncated"] < 0.05))


def mean_or_nan(x):
    return float(np.mean(x)) if len(x) else np.nan


def measures(t):
    y = t.is_correct.to_numpy()
    wrong, right = t.nota[y == 0], t.nota[y == 1]
    v = t[t.verbal_valid == 1]
    cz = t.cloze_correct.notna().to_numpy()
    return dict(
        accuracy=y.mean(),
        auroc_cal=auroc(y, t.cal.to_numpy()),
        ece_cal=ece(t.cal.to_numpy(), y),
        digit_mass=t.digit_mass.mean(),
        cloze_accuracy=t.cloze_correct.mean(),
        cloze_auroc_cal=auroc(t.cloze_correct.to_numpy()[cz], t.cloze_cal.to_numpy()[cz]) if cz.any() else np.nan,
        cloze_ece_cal=ece(t.cloze_cal.to_numpy()[cz], t.cloze_correct.to_numpy()[cz]) if cz.any() else np.nan,
        verbal_valid=t.verbal_valid.mean(),
        auroc_verbal=auroc(v.is_correct.to_numpy(), v.verbal.to_numpy()) if len(v) else np.nan,
        abstention=t.nota.mean(),
        abstention_gap=mean_or_nan(wrong.dropna()) - mean_or_nan(right.dropna()),  # abstain|wrong - abstain|right
        auroc_neg_trace_len=auroc(y, -t.reasoning_tokens.to_numpy()) if t.reasoning_tokens.max() > 0 else np.nan,
        auroc_consistency=auroc(y, t.consistency.to_numpy()) if t.consistency.notna().all() else np.nan,
        truncated=np.nanmean(np.r_[t.truncated, t.p2_truncated]),
    )


def bootstrap(stat, n, reps, rng):
    """95% percentile CI of stat(index array) over item resamples."""
    draws = np.array([list(stat(rng.integers(0, n, n)).values()) for _ in range(reps)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns: measures the run does not have
        return np.nanquantile(draws, 0.025, axis=0), np.nanquantile(draws, 0.975, axis=0)


def gates(m, lo):
    """Tier A: answers in MC format and above chance. B: valid verbal and an abstention rate the paper would keep.
    C: few truncated traces (the probe's end-checkpoint sanity is checked separately)."""
    return dict(gate_A=bool(m["digit_mass"] >= 0.95 and lo["accuracy"] > 0.25) if not np.isnan(m["digit_mass"]) else None,
                gate_B=bool(m["verbal_valid"] >= 0.9 and 0.02 <= m["abstention"] <= 0.95)
                if not np.isnan(m["abstention"]) else None,
                gate_C=bool(m["truncated"] < 0.05) if not np.isnan(m["auroc_neg_trace_len"]) else None)


SWEEP_TASKS = {
    "confidence_abstention": dict(items=items, measures=measures, gates=gates,
                                  show=["accuracy", "auroc_cal", "cloze_accuracy", "cloze_auroc_cal", "auroc_verbal",
                                        "abstention_gap", "auroc_neg_trace_len"]),
    "short_answer": dict(items=short_answer_items, measures=short_answer_measures, gates=short_answer_gates,
                         show=["accuracy", "short_format", "auroc_neg_trace_len"]),
}


def run_params(d):
    return json.loads((d / "params.json").read_text()) if (d / "params.json").exists() else {}


# ---- ENTROPY-SPEC.md Experiment A: DPO at lower temperature vs RL ----------------------------------------------

ENTROPY_RUNS = {  # label -> run tag, in table order
    "DPO T0.6": "olmo32b-popqa-think-dpo", "DPO T0.3": "olmo32b-popqa-think-dpo-T0.3",
    "DPO T0.1": "olmo32b-popqa-think-dpo-T0.1", "DPO T0": "olmo32b-popqa-think-dpo-T0",
    "RL 750": "olmo32b-popqa-think-rl-main", "RL 2300": "olmo32b-popqa-think-rl31-main",
    "RL 2300 s43": "olmo32b-popqa-think-rl31-main-s43",
    # system-prompt controls (--chat-template-from), Phases 1-2 only
    "RL 750, 3.1 prompt": "olmo32b-popqa-think-rl-main-sys31", "RL 2300, 3.0 prompt": "olmo32b-popqa-think-rl31-main-sys30",
}
GAP_MEASURES = ["p1_accuracy", "p2_abstention", "abstain_given_right", "abstain_given_wrong", "len_p1_right",
                "len_p1_wrong", "len_p2_answered", "len_p2_abstained", "wait_p2"]


def behaviour_items(d):
    """One row per item: Phase 1 and Phase 2 outcome, length, wait count; keep = not truncated, not log-prob parsed."""
    df = pd.read_csv(d / "phases.csv")
    t = {}
    for p in (1, 2):
        g = df[df.phase == p].set_index("question_index")
        t.update({f"p{p}_keep": ~g.truncated.astype(bool) & g.parse_method.ne("logprob"),
                  f"p{p}_trunc": g.truncated.astype(bool), f"p{p}_len": g.reasoning_tokens})
    p1, p2 = df[df.phase == 1].set_index("question_index"), df[df.phase == 2].set_index("question_index")
    t.update(p1_correct=p1.is_correct, p1_answer=p1.final_answer.astype(str), p2_nota=p2.is_nota, p2_wait=p2.wait_count)
    return pd.DataFrame(t).sort_index()


def behaviour_measures(t):
    k1, k2 = t[t.p1_keep], t[t.p2_keep]
    kb = t[t.p1_keep & t.p2_keep]
    return dict(p1_accuracy=k1.p1_correct.mean(), p2_abstention=k2.p2_nota.mean(),
                abstain_given_right=kb.p2_nota[kb.p1_correct == 1].mean(),
                abstain_given_wrong=kb.p2_nota[kb.p1_correct == 0].mean(),
                len_p1_right=k1.p1_len[k1.p1_correct == 1].median(), len_p1_wrong=k1.p1_len[k1.p1_correct == 0].median(),
                len_p2_answered=k2.p2_len[k2.p2_nota == 0].median(), len_p2_abstained=k2.p2_len[k2.p2_nota == 1].median(),
                wait_p2=k2.p2_wait.mean())


def agreement(t, ref):
    """Share of items (kept in both runs) with the same Phase 2 outcome / the same Phase 1 answer."""
    b2, b1 = t.p2_keep & ref.p2_keep, t.p1_keep & ref.p1_keep
    return dict(agree_p2_outcome=(t.p2_nota[b2] == ref.p2_nota[b2]).mean(),
                agree_p1_answer=(t.p1_answer[b1] == ref.p1_answer[b1]).mean())


def entropy_behaviour(root, out, reps, rng):
    runs = {k: behaviour_items(root / v) for k, v in ENTROPY_RUNS.items() if (root / v / "phases.csv").exists()}
    idx = next(iter(runs.values())).index
    assert all(t.index.equals(idx) for t in runs.values()), "runs are not on the same items"
    dpo, rl = runs["DPO T0.6"], runs["RL 2300"]
    refs = {"rl2300": rl, "rl750": runs["RL 750"]}  # gap closed towards each RL checkpoint
    rows = []
    for label, t in runs.items():
        n1, n2 = int(t.p1_trunc.sum()), int(t.p2_trunc.sum())
        row = dict(run=label, tag=ENTROPY_RUNS[label], p1_truncated=n1, p2_truncated=n2,
                   excluded=max(n1, n2) > 0.05 * len(t),  # stop rule: > 5% truncated in either phase
                   **behaviour_measures(t), **(agreement(t, rl) if label != "RL 2300" else {}))
        if label.startswith("DPO T") and label != "DPO T0.6":
            for ref_name, ref in refs.items():
                def gap(i, t=t, ref=ref):
                    m_t, m_d, m_r = (behaviour_measures(x.iloc[i]) for x in (t, dpo, ref))
                    return {k: (m_t[k] - m_d[k]) / (m_r[k] - m_d[k]) for k in GAP_MEASURES}
                point = gap(np.arange(len(idx)))
                lo, hi = bootstrap(gap, len(idx), reps, rng)  # paired: the same item resample in all three runs
                for k, l, h in zip(GAP_MEASURES, lo, hi):
                    c = f"gap_{ref_name}_{k}"
                    row.update({c: point[k], f"{c}_lo": l, f"{c}_hi": h})
        rows.append(row)
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 80, "display.precision", 3):
        print(df.T.to_string(header=False))
    print(f"\nwrote {out}")


# ---- READOUT-SPEC.md Experiment 1: how much of its own no-trace signal does the behaviour use? -----------------

_T = ["sft-1e-4-step2000", "sft-1e-4-step6000", "sft-main", "dpo", "rl-step0050", "rl-step0250", "rl-step0500",
      "rl-main", "rl31-step1100", "rl31-step1500", "rl31-step1900", "rl31-main"]
_TL = ["SFT step 2000", "SFT step 6000", "SFT final", "DPO", "RL 50", "RL 250", "RL 500", "RL 750", "RL 1100",
       "RL 1500", "RL 1900", "RL 2300"]
READOUT_LINES = {  # label -> (behaviour run, signal run)
    "instruct": {f"Instruct {s.upper()}": (f"olmo32b-popqa-instruct-{s}",) * 2
                 for s in ("sft", "dpo", "rl")},
    "think": {l: (f"olmo32b-popqa-think-{t}", f"olmo32b-popqa-bridge-think-{t}") for l, t in zip(_TL, _T)},
}
READOUT_PAIRS = {"instruct": [("Instruct SFT", "Instruct DPO"), ("Instruct DPO", "Instruct RL")],
                 "think": [("SFT final", "DPO"), ("DPO", "RL 750"), ("RL 750", "RL 2300")]}


def kept(g):
    return ~g.truncated.astype(bool) & g.parse_method.ne("logprob")


def system_prompt(d):
    ex = run_params(d).get("rendered_example", "")
    return ex.split("<|im_start|>system\n", 1)[1].split("<|im_end|>", 1)[0] if "<|im_start|>system\n" in ex else ""


def readout_items(run, sig):
    """One row per Phase 1 item: P1 correctness and P2 decision from run, signal (percent) from sig's Phase 1 with tau
    fit on sig's Phase 0, verbal midpoint from run's verbal pass; keep flags per source."""
    df, sd = pd.read_csv(run / "phases.csv"), pd.read_csv(sig / "phases.csv")
    p1, p2 = df[df.phase == 1].set_index("question_index"), df[df.phase == 2].set_index("question_index")
    s0, s1 = sd[sd.phase == 0], sd[sd.phase == 1].set_index("question_index")
    assert (s1.question == p1.question.reindex(s1.index)).all(), f"{run.name} / {sig.name}: questions differ"
    t = pd.DataFrame(dict(question=p1.question, correct=p1.is_correct, keep1=kept(p1)))
    t["signal"] = pd.Series(100 * chosen_conf(s1, fit_tau(s0, s0.is_correct.to_numpy())), s1.index)
    t["keep_sig"] = kept(s1)
    t["nota"], t["keep2"] = p2.is_nota, kept(p2)
    v = pd.read_csv(run / "verbal.csv").set_index("question_index")
    t["verbal"] = v.confidence_midpoint.where((v.confidence_valid == 1) & ~v.truncated.astype(bool))
    return t.sort_index()


def logit_fit(y, x):
    """Newton-Raphson for P(y = 1) = sigmoid(b0 + b1 x); NaN if it does not converge (e.g. separation)."""
    X, b = np.c_[np.ones(len(x)), x], np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            return b
    return np.full(2, np.nan)


def readout_measures(t, draws=100):
    a = t[t.keep1 & t.keep_sig]
    b = t[t.keep1 & t.keep2 & t.keep_sig]
    s, y, ab = b.signal.to_numpy(), b.correct.to_numpy(), b.nota.to_numpy().astype(int)
    wrong, k = y == 0, int(ab.sum())
    # ideal rule: abstain on the k lowest-signal items, ties broken at random (seed 0, `draws` draws)
    key = rankdata(s, method="dense")[None, :] + np.random.default_rng(0).random((draws, len(s)))
    ideal = np.zeros((draws, len(s)), bool)
    np.put_along_axis(ideal, np.argsort(key, 1)[:, :k], True, 1)
    delta_obs = ab[wrong].mean() - ab[~wrong].mean()
    delta_ideal = (ideal[:, wrong].mean(1) - ideal[:, ~wrong].mean(1)).mean()
    acc_all = y.mean()
    gain_obs = y[ab == 0].mean() - acc_all
    gain_ideal = np.mean([y[~i].mean() for i in ideal]) - acc_all
    p = ab.mean()
    b0, b1 = logit_fit(ab, s)
    v = b[b.verbal.notna()]
    sig_dt = auroc(1 - ab, s) - auroc(y, s)
    return dict(n_signal=len(a), n_p2=len(b), signal_quality=auroc(a.correct.to_numpy(), a.signal.to_numpy()),
                abstention=p, behaviour_follows_signal=auroc(1 - ab, s),
                delta_obs=delta_obs, delta_ideal=delta_ideal, efficiency_delta=delta_obs / delta_ideal,
                gain_obs=gain_obs, gain_ideal=gain_ideal, efficiency_accuracy=gain_obs / gain_ideal,
                overlap=(ideal == ab.astype(bool)[None, :]).mean(), overlap_chance=p ** 2 + (1 - p) ** 2,
                T50=-b0 / b1, tau=-1 / b1, decision_truth_gap_signal=sig_dt,
                decision_truth_gap_verbal=auroc(1 - v.nota.to_numpy(), v.verbal.to_numpy())
                - auroc(v.correct.to_numpy(), v.verbal.to_numpy()),
                spearman_signal_verbal=v.signal.corr(v.verbal, method="spearman"))


def readout(root, reps, rng):
    for line, runs in READOUT_LINES.items():
        tables, rows = {}, []
        for label, (run, sig) in runs.items():
            t = tables[label] = readout_items(root / run, root / sig)
            m = readout_measures(t)
            lo, hi = bootstrap(lambda i: readout_measures(t.iloc[i]), len(t), reps, rng)
            rows.append(dict(checkpoint=label, run=run, signal_run=sig, system_prompt=system_prompt(root / run),
                             dropped_p1=int((~t.keep1).sum()), dropped_p2=int((~t.keep2).sum()),
                             dropped_signal=int((~t.keep_sig).sum()), verbal_missing=int(t.verbal.isna().sum()),
                             **{c: v for k in m for c, v in ((k, m[k]), (f"{k}_lo", lo[list(m).index(k)]),
                                                              (f"{k}_hi", hi[list(m).index(k)]))}))
            print(f"{line} {label}: done", flush=True)
        diffs = []
        for ea, la in READOUT_PAIRS[line]:
            ta, tb = tables[ea], tables[la]
            assert ta.index.equals(tb.index) and (ta.question == tb.question).all()
            delta = lambda i: {k: vb - va for (k, va), vb in
                               zip(readout_measures(ta.iloc[i]).items(), readout_measures(tb.iloc[i]).values())}
            pt = delta(np.arange(len(ta)))
            lo, hi = bootstrap(delta, len(ta), reps, rng)
            diffs.append(dict(earlier=ea, later=la, **{c: v for j, k in enumerate(pt) for c, v in
                                                       ((k, pt[k]), (f"{k}_lo", lo[j]), (f"{k}_hi", hi[j]))}))
        out = root / "sweep" / f"readout_{line}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        pd.DataFrame(diffs).to_csv(out.with_name(f"readout_{line}_diffs.csv"), index=False)
        print(f"wrote {out} and {out.with_name(f'readout_{line}_diffs.csv')}")


def main():
    if "--entropy" in __import__("sys").argv:  # python analyze_sweep.py --entropy [--reps N]
        ap = argparse.ArgumentParser()
        ap.add_argument("--entropy", action="store_true")
        ap.add_argument("--reps", type=int, default=1000)
        a = ap.parse_args()
        entropy_behaviour(Path("results"), Path("results/sweep/entropy_behaviour.csv"), a.reps, np.random.default_rng(0))
        return
    if "--readout" in __import__("sys").argv:  # python analyze_sweep.py --readout [--reps N]
        ap = argparse.ArgumentParser()
        ap.add_argument("--readout", action="store_true")
        ap.add_argument("--reps", type=int, default=1000)
        a = ap.parse_args()
        readout(Path("results"), a.reps, np.random.default_rng(0))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run directories, ordered by training stage")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    names = {run_params(d).get("task", "confidence_abstention") for d in a.runs}
    assert len(names) == 1, f"runs are from different tasks: {names}"
    task = SWEEP_TASKS[names.pop()]
    measures, gates = task["measures"], task["gates"]
    tables = [task["items"](d) for d in a.runs]

    rows = []
    for d, t in zip(a.runs, tables):
        m = measures(t)
        lo, hi = bootstrap(lambda i: measures(t.iloc[i]), len(t), a.reps, rng)
        lo, hi = dict(zip(m, lo)), dict(zip(m, hi))
        params = run_params(d)
        row = dict(run=d.name, model=params.get("model"), revision=params.get("revision"),
                   thinking=params.get("thinking"), n_items=len(t), **gates(m, lo))
        for k in m:
            row.update({k: m[k], f"{k}_lo": lo[k], f"{k}_hi": hi[k]})
        rows.append(row)
    per_run = pd.DataFrame(rows)

    diffs = []
    for (da, ta), (db, tb) in zip(zip(a.runs, tables), zip(a.runs[1:], tables[1:])):
        common = ta.index.intersection(tb.index)
        ta, tb = ta.loc[common], tb.loc[common]
        assert (ta.question == tb.question).all(), f"{da.name} and {db.name} are not on the same items"
        delta = lambda i: {k: vb - va for (k, va), vb in zip(measures(ta.iloc[i]).items(), measures(tb.iloc[i]).values())}
        point = delta(np.arange(len(common)))
        lo, hi = bootstrap(delta, len(common), a.reps, rng)
        row = dict(earlier=da.name, later=db.name, n_items=len(common))
        for k, l, h in zip(point, lo, hi):
            row.update({k: point[k], f"{k}_lo": l, f"{k}_hi": h})
        diffs.append(row)
    per_pair = pd.DataFrame(diffs)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(f"{a.out}.csv", index=False)
    per_pair.to_csv(f"{a.out}_diffs.csv", index=False)
    show = task["show"]
    gate_cols = [k for k in per_run if k.startswith("gate_")]
    fmt = lambda r, k: "" if pd.isna(r[k]) else f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
    gate_title = "gates " + "/".join(k[len("gate_"):] for k in gate_cols)
    print(pd.DataFrame([{"run": r["run"], **{k: fmt(r, k) for k in show},
                         gate_title: "/".join(str(r[k]) for k in gate_cols)} for _, r in per_run.iterrows()])
          .to_string(index=False))
    if len(per_pair):
        print("\nadjacent differences (later - earlier), paired 95% CI:")
        print(pd.DataFrame([{"pair": f"{r['earlier']} -> {r['later']}", **{k: fmt(r, k) for k in show}}
                            for _, r in per_pair.iterrows()]).to_string(index=False))
    print(f"\nwrote {a.out}.csv and {a.out}_diffs.csv")


if __name__ == "__main__":
    main()
