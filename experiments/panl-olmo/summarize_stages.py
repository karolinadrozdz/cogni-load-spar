"""§6 across checkpoints: table and main figure from results/s6_<stage>/stage_metrics.json.

    python summarize_stages.py     # -> results/s6_stages.json, results/figures/s6_panl_gains.{png,pdf}
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
STAGES = ["base", "sft", "dpo", "final"]
LABELS = {"base": "Base", "sft": "Instruct-SFT", "dpo": "Instruct-DPO", "final": "Instruct (RLVR)"}


def main():
    m = {s: json.load(open(p)) for s in STAGES
         if (p := HERE / "results" / f"s6_{s}" / "stage_metrics.json").exists()}
    st = list(m)
    rows = {}
    for s in st:
        r = m[s]
        rows[s] = {
            "n": r["n"], "accuracy": r["accuracy"], "abstain_rate": r["abstain_rate"],
            "copy_share_conf": r["copy_share_conf"], "copy_share_decision": r["copy_share_decision"],
            "letter_share_decision": r["letter_share_decision"],
            "auroc_expected_conf": r["auroc_correct"]["expected_conf"],
            "auroc_expected_conf_adj": r["auroc_correct"]["expected_conf_copy_adjusted"],
            "auroc_p_commit": r["auroc_correct"]["p_commit"],
            "auroc_p_commit_adj": r["auroc_correct"]["p_commit_copy_adjusted"],
            "auroc_lp_mean": r["auroc_correct"]["lp_mean"],
            "auroc_log_probs_stacked": r["auroc_correct"]["log_probs_stacked"],
            **{f"{t}_{k}": r[f"probe_{t}"][k] for t in ("correct", "decision")
               for k in ("best_layer", "kind")},
            **{f"{t}_panl": r[f"probe_{t}"]["models"]["PANL"] for t in ("correct", "decision")},
            **{f"{t}_gain": r[f"probe_{t}"]["gain_PANL_over_AC+LP"] for t in ("correct", "decision")},
            "decision_adj_panl": r["probe_decision_adjusted"]["models"]["PANL"],
            "decision_adj_gain": r["probe_decision_adjusted"]["gain_PANL_over_AC+LP"],
            "phase2_other_mass": r["phase2_other_mass"],
        }
        wl = r["probe_decision"].get("within_letter")
        if wl:
            rows[s]["decision_panl_within_letter"] = wl["PANL"]
            rows[s]["decision_gain_within_letter"] = wl["gain_PANL_over_AC+LP"]
    (HERE / "results" / "s6_stages.json").write_text(json.dumps(rows, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = range(len(st))
    for key, lab, col, ls in (("correct_gain", "correctness", "C0", "-"),
                              ("decision_gain", "decision (letter + exemplar decisions in baseline)",
                               "C3", "-"),
                              ("decision_gain_within_letter", "decision, AUROC within letter group",
                               "C3", "--")):
        if not all(key in rows[s] for s in st):
            continue
        e = [rows[s][key] for s in st]
        axes[0].errorbar(x, [v["est"] for v in e],
                         yerr=[[v["est"] - v["lo"] for v in e], [v["hi"] - v["est"] for v in e]],
                         marker="o", capsize=4, color=col, ls=ls, label=lab)
    axes[0].axhline(0, color="k", lw=0.5)
    axes[0].set_xticks(list(x), [LABELS[s] for s in st])
    axes[0].set_ylabel("PANL gain over AC + log-probs (AUROC)")
    axes[0].set_title("What the post-answer state adds, by training stage", fontsize=10)
    axes[0].legend(fontsize=8)
    for key, lab, col, ls in (("correct_panl", "PANL → correctness", "C0", "-"),
                              ("decision_panl", "PANL → decision", "C3", "-"),
                              ("auroc_expected_conf_adj", "verbal conf → correctness (adj.)",
                               "C2", "--"),
                              ("auroc_log_probs_stacked", "log-probs → correctness", "C7", ":")):
        e = [rows[s][key] for s in st]
        axes[1].errorbar(x, [v["est"] for v in e],
                         yerr=[[v["est"] - v["lo"] for v in e], [v["hi"] - v["est"] for v in e]],
                         marker="o", capsize=3, color=col, ls=ls, label=lab)
    axes[1].set_xticks(list(x), [LABELS[s] for s in st])
    axes[1].set_ylabel("AUROC")
    axes[1].set_title("Probe and behavioural AUROCs", fontsize=10)
    axes[1].legend(fontsize=7)
    fig.suptitle("Olmo 3 7B, TriviaQA (2,000 unique questions), plain-text few-shot, 0–100 scale",
                 fontsize=9)
    fig.tight_layout()
    (HERE / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(HERE / "results" / "figures" / "s6_panl_gains.png", dpi=150)
    fig.savefig(HERE / "results" / "figures" / "s6_panl_gains.pdf")
    f = lambda v: "%.3f [%.3f, %.3f]" % (v["est"], v["lo"], v["hi"])  # noqa: E731
    for s in st:
        r = rows[s]
        print(f"{s:6s} acc {f(r['accuracy'])} abst {f(r['abstain_rate'])} copy conf "
              f"{r['copy_share_conf']['est']:.2f} dec {r['copy_share_decision']['est']:.2f}")
        print(f"       gain corr {f(r['correct_gain'])} (L{r['correct_best_layer']['PANL']}) "
              f"gain dec {f(r['decision_gain'])} (L{r['decision_best_layer']['PANL']}, "
              f"{r['decision_kind']})")


if __name__ == "__main__":
    main()
