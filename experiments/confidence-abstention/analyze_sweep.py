"""Headline measures per checkpoint for run directories given in training-stage order, with bootstrap CIs per
checkpoint and paired bootstrap CIs for the difference between adjacent checkpoints.

    python analyze_sweep.py results/olmo32b-s1-step1000 results/olmo32b-s1-step2000 ... --out results/sweep_olmo32b
    python analyze_sweep.py --entropy [--reps N]   # ENTROPY-SPEC Exp A on runs.ENTROPY_RUNS -> results/sweep/entropy_behaviour.csv
    python analyze_sweep.py --readout [--reps N]   # READOUT-SPEC Exp 1 on runs.READOUT_LINES -> results/sweep/readout_*.csv

Writes <out>.csv (one row per run: each measure and its 95% CI) and <out>_diffs.csv (one row per adjacent pair:
later minus earlier, paired 95% CI). Paired = the same Phase 1 items are resampled in both runs, so item
difficulty cancels. tau stays at each run's Phase 0 fit. A measure is NaN where the run lacks it (no Phase 2 or
verbal pass in base mode, no trace when not thinking). The gate_A/B/C columns say whether each tier's measures
mean anything for that checkpoint (None = tier not measured).

The measures depend on the task the runs used (params.json "task"; absent = confidence_abstention): each entry of
SWEEP_TASKS gives items(run_dir) -> one row per item, indexed by item id, with a `question` column (checked to match
across runs); measures(items) -> dict of floats; gates(measures, ci_lo) -> dict of gate_* flags; show = columns printed.
Adding a task: TASKS.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import runs as R
from analyze import CLOZE, chosen_conf, cloze_choice, ece, fit_tau, kept
from prompts import system_prompt
from stats import (abstain_delta, auroc, bootstrap, ci_columns, ideal_abstention, logit_newton, paired_diff,
                   with_ci)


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


def trace_len_auroc(t, y):
    """AUROC of -trace length for correctness; NaN without traces."""
    return auroc(y, -t.reasoning_tokens.to_numpy()) if t.reasoning_tokens.max() > 0 else np.nan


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
        auroc_neg_trace_len=trace_len_auroc(t, y),
        auroc_consistency=auroc(y, t.consistency.to_numpy()) if t.consistency.notna().all() else np.nan,
        truncated=np.nanmean(np.r_[t.truncated, t.p2_truncated]),
    )


def gates(m, lo):
    """Tier A: answers in MC format and above chance. B: valid verbal and an abstention rate the paper would keep.
    C: few truncated traces (the probe's end-checkpoint sanity is checked separately)."""
    return dict(gate_A=bool(m["digit_mass"] >= 0.95 and lo["accuracy"] > 0.25) if not np.isnan(m["digit_mass"]) else None,
                gate_B=bool(m["verbal_valid"] >= 0.9 and 0.02 <= m["abstention"] <= 0.95)
                if not np.isnan(m["abstention"]) else None,
                gate_C=bool(m["truncated"] < 0.05) if not np.isnan(m["auroc_neg_trace_len"]) else None)


def short_answer_items(d):
    a = pd.read_csv(d / "answers.csv")
    t = a[["question_index", "question", "is_correct", "truncated", "reasoning_tokens"]].copy()
    t["short"] = (a.answer_words <= 5).astype(int)
    return t.set_index("question_index")


def short_answer_measures(t):
    y = t.is_correct.to_numpy()
    return dict(accuracy=y.mean(), short_format=t.short.mean(), auroc_neg_trace_len=trace_len_auroc(t, y),
                truncated=t.truncated.mean())


def short_answer_gates(m, lo):
    """Accuracy only measures knowledge where the model answers in the short format."""
    return dict(gate_format=bool(m["short_format"] >= 0.9 and m["truncated"] < 0.05))


SWEEP_TASKS = {
    "confidence_abstention": dict(items=items, measures=measures, gates=gates,
                                  show=["accuracy", "auroc_cal", "cloze_accuracy", "cloze_auroc_cal", "auroc_verbal",
                                        "abstention_gap", "auroc_neg_trace_len"]),
    "short_answer": dict(items=short_answer_items, measures=short_answer_measures, gates=short_answer_gates,
                         show=["accuracy", "short_format", "auroc_neg_trace_len"]),
}


def run_params(d):
    return json.loads((d / "params.json").read_text()) if (d / "params.json").exists() else {}


def sweep(run_dirs, out, reps, rng):
    names = {run_params(d).get("task", "confidence_abstention") for d in run_dirs}
    assert len(names) == 1, f"runs are from different tasks: {names}"
    task = SWEEP_TASKS[names.pop()]
    measures, gates = task["measures"], task["gates"]
    tables = [task["items"](d) for d in run_dirs]

    rows = []
    for d, t in zip(run_dirs, tables):
        m, lo, hi = with_ci(measures, t, reps, rng)
        params = run_params(d)
        rows.append(dict(run=d.name, model=params.get("model"), revision=params.get("revision"),
                         thinking=params.get("thinking"), n_items=len(t), **gates(m, dict(zip(m, lo))),
                         **ci_columns(m, lo, hi)))
    per_run = pd.DataFrame(rows)

    diffs = []
    for (da, ta), (db, tb) in zip(zip(run_dirs, tables), zip(run_dirs[1:], tables[1:])):
        common = ta.index.intersection(tb.index)
        ta, tb = ta.loc[common], tb.loc[common]
        assert (ta.question == tb.question).all(), f"{da.name} and {db.name} are not on the same items"
        diffs.append(dict(earlier=da.name, later=db.name, n_items=len(common),
                          **ci_columns(*paired_diff(measures, ta, tb, reps, rng))))
    per_pair = pd.DataFrame(diffs)

    out.parent.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(f"{out}.csv", index=False)
    per_pair.to_csv(f"{out}_diffs.csv", index=False)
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
    print(f"\nwrote {out}.csv and {out}_diffs.csv")


# ---- ENTROPY-SPEC.md Experiment A: DPO at lower temperature vs RL ----------------------------------------------

GAP_MEASURES = ["p1_accuracy", "p2_abstention", "abstain_given_right", "abstain_given_wrong", "len_p1_right",
                "len_p1_wrong", "len_p2_answered", "len_p2_abstained", "wait_p2"]


def behaviour_items(d):
    """One row per item: Phase 1 and Phase 2 outcome, length, wait count; keep = analyze.kept."""
    df = pd.read_csv(d / "phases.csv")
    t = {}
    for p in (1, 2):
        g = df[df.phase == p].set_index("question_index")
        t.update({f"p{p}_keep": kept(g), f"p{p}_trunc": g.truncated.astype(bool), f"p{p}_len": g.reasoning_tokens})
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
    runs = {k: behaviour_items(root / v) for k, v in R.ENTROPY_RUNS.items() if (root / v / "phases.csv").exists()}
    idx = next(iter(runs.values())).index
    assert all(t.index.equals(idx) for t in runs.values()), "runs are not on the same items"
    dpo, rl = runs["DPO T0.6"], runs["RL 2300"]
    refs = {"rl2300": rl, "rl750": runs["RL 750"]}  # gap closed towards each RL checkpoint
    rows = []
    for label, t in runs.items():
        n1, n2 = int(t.p1_trunc.sum()), int(t.p2_trunc.sum())
        row = dict(run=label, tag=R.ENTROPY_RUNS[label], p1_truncated=n1, p2_truncated=n2,
                   excluded=max(n1, n2) > 0.05 * len(t),  # stop rule: > 5% truncated in either phase
                   **behaviour_measures(t), **(agreement(t, rl) if label != "RL 2300" else {}))
        if label.startswith("DPO T") and label != "DPO T0.6":
            for ref_name, ref in refs.items():
                def gap(i, t=t, ref=ref):
                    m_t, m_d, m_r = (behaviour_measures(x.iloc[i]) for x in (t, dpo, ref))
                    return {k: (m_t[k] - m_d[k]) / (m_r[k] - m_d[k]) for k in GAP_MEASURES}
                # paired: the same item resample in all three runs
                row.update(ci_columns(gap(np.arange(len(idx))), *bootstrap(gap, len(idx), reps, rng),
                                      prefix=f"gap_{ref_name}_"))
        rows.append(row)
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 80, "display.precision", 3):
        print(df.T.to_string(header=False))
    print(f"\nwrote {out}")


# ---- READOUT-SPEC.md Experiment 1: how much of its own no-trace signal does the behaviour use? -----------------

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


def readout_measures(t, draws=100):
    a = t[t.keep1 & t.keep_sig]
    b = t[t.keep1 & t.keep2 & t.keep_sig]
    s, y, ab = b.signal.to_numpy(), b.correct.to_numpy(), b.nota.to_numpy().astype(int)
    wrong = y == 0
    ideal = ideal_abstention(s, int(ab.sum()), draws)
    delta_obs, delta_ideal = abstain_delta(ab, wrong), abstain_delta(ideal, wrong).mean()
    acc_all = y.mean()
    gain_obs = y[ab == 0].mean() - acc_all
    gain_ideal = np.mean([y[~i].mean() for i in ideal]) - acc_all
    p = ab.mean()
    coef, converged = logit_newton(np.c_[np.ones(len(s)), s], ab, ridge=1e-9, max_iter=50, tol=1e-8)
    b0, b1 = coef if converged else (np.nan, np.nan)  # no convergence: e.g. separation
    v = b[b.verbal.notna()]
    return dict(n_signal=len(a), n_p2=len(b), signal_quality=auroc(a.correct.to_numpy(), a.signal.to_numpy()),
                abstention=p, behaviour_follows_signal=auroc(1 - ab, s),
                delta_obs=delta_obs, delta_ideal=delta_ideal, efficiency_delta=delta_obs / delta_ideal,
                gain_obs=gain_obs, gain_ideal=gain_ideal, efficiency_accuracy=gain_obs / gain_ideal,
                overlap=(ideal == ab.astype(bool)[None, :]).mean(), overlap_chance=p ** 2 + (1 - p) ** 2,
                T50=-b0 / b1, tau=-1 / b1, decision_truth_gap_signal=auroc(1 - ab, s) - auroc(y, s),
                decision_truth_gap_verbal=auroc(1 - v.nota.to_numpy(), v.verbal.to_numpy())
                - auroc(v.correct.to_numpy(), v.verbal.to_numpy()),
                spearman_signal_verbal=v.signal.corr(v.verbal, method="spearman"))


def readout(root, reps, rng):
    for line, runs in R.READOUT_LINES.items():
        tables, rows = {}, []
        for label, (run, sig) in runs.items():
            t = tables[label] = readout_items(root / run, root / sig)
            rows.append(dict(checkpoint=label, run=run, signal_run=sig,
                             system_prompt=system_prompt(run_params(root / run).get("rendered_example", "")),
                             dropped_p1=int((~t.keep1).sum()), dropped_p2=int((~t.keep2).sum()),
                             dropped_signal=int((~t.keep_sig).sum()), verbal_missing=int(t.verbal.isna().sum()),
                             **ci_columns(*with_ci(readout_measures, t, reps, rng))))
            print(f"{line} {label}: done", flush=True)
        diffs = []
        for ea, la in R.READOUT_PAIRS[line]:
            ta, tb = tables[ea], tables[la]
            assert ta.index.equals(tb.index) and (ta.question == tb.question).all()
            diffs.append(dict(earlier=ea, later=la, **ci_columns(*paired_diff(readout_measures, ta, tb, reps, rng))))
        out = root / "sweep" / f"readout_{line}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        pd.DataFrame(diffs).to_csv(out.with_name(f"readout_{line}_diffs.csv"), index=False)
        print(f"wrote {out} and {out.with_name(f'readout_{line}_diffs.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path, help="run directories, ordered by training stage")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--entropy", action="store_true", help="ENTROPY-SPEC Exp A on runs.ENTROPY_RUNS")
    ap.add_argument("--readout", action="store_true", help="READOUT-SPEC Exp 1 on runs.READOUT_LINES")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    if a.entropy:
        entropy_behaviour(Path("results"), Path("results/sweep/entropy_behaviour.csv"), a.reps, rng)
    elif a.readout:
        readout(Path("results"), a.reps, rng)
    else:
        if not a.runs or a.out is None:
            ap.error("run directories and --out are required")
        sweep(a.runs, a.out, a.reps, rng)


if __name__ == "__main__":
    main()
