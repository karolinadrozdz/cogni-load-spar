"""§6 with the decision as continuous P(abstain) and words: table and main figure.

Phase 2 per stage: base = plain-text few-shot (words_plain); SFT/DPO/final = chat, (a) few-shot in
the user turn with 'Decision:' opening the reply (words_chatfs) and (b) zero-shot (words_chat).
(a) is primary if it keeps >= 0.90 of the probability on the two words at all three
post-trained checkpoints, else (b). Reference: the final model's chat-letters Phase 2
(results/minimal/ref_letters_metrics.json).

    python summarize_phase2w.py   # -> results/s6_phase2w.json, results/figures/s6_gains_words.{png,pdf}
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
POST = ["sft", "dpo", "final"]
LABELS = {"base": "Base\n(plain text)", "sft": "Instruct-SFT\n(chat)",
          "dpo": "Instruct-DPO\n(chat)", "final": "Instruct\n(chat)"}


def row(m):
    g = lambda t: m[t]["gain_PANL_over_AC+LP"]  # noqa: E731
    return {"n": m["n"], "word_mass": m["format"]["phase2_letter_mass_mean"],
            "abstain_rate": m["abstain_rate"],
            "order_effect_abstain_rate": m["order_effect_abstain_rate"],
            "order_effect_mean_p_abstain": m["order_effect_mean_p_abstain"],
            "order_share": m["letter_share_decision"], "copy_share": m["copy_share_decision"],
            "auroc_p_commit_correct": m["auroc_correct"]["p_commit"],
            "panl_r2_rank": m["probe_decision_rank"]["models"]["PANL"],
            "baseline_r2_rank": m["probe_decision_rank"]["models"]["AC+LP"],
            "baseline_auroc_median": m["probe_decision_median"]["models"]["AC+LP"],
            "gain_rank_r2": g("probe_decision_rank"),
            # point estimate: the gain as a share of what the baseline leaves unexplained
            "gain_rank_r2_partial": g("probe_decision_rank")["est"]
            / (1 - m["probe_decision_rank"]["models"]["AC+LP"]["est"]),
            "best_layer_rank": m["probe_decision_rank"]["best_layer"]["PANL"],
            "panl_auroc_median": m["probe_decision_median"]["models"]["PANL"],
            "gain_median_auroc": g("probe_decision_median"),
            "best_layer_median": m["probe_decision_median"]["best_layer"]["PANL"],
            "panl_correct": m["probe_correct"]["models"]["PANL"],
            "gain_correct": m["probe_correct"]["gain_PANL_over_AC+LP"],
            "best_layer_correct": m["probe_correct"]["best_layer"]["PANL"]}


def main():
    load = lambda s, v: json.load(open(HERE / "results" / f"s6_{s}"  # noqa: E731
                                       / f"stage_metrics_{v}.json"))
    out = {"base": {"words_plain": row(load("base", "words_plain"))}}
    for s in POST:
        out[s] = {v: row(load(s, v)) for v in ("words_chatfs", "words_chat")}
    sp = HERE / "results" / "s6_sft" / "stage_metrics_words_plain.json"
    if sp.exists():  # same-format check against base (2026-12-03)
        out["sft"]["words_plain"] = row(json.load(open(sp)))
    fs_ok = {s: out[s]["words_chatfs"]["word_mass"] >= 0.90 for s in POST}
    primary = "words_chatfs" if all(fs_ok.values()) else "words_chat"
    secondary = "words_chat" if primary == "words_chatfs" else "words_chatfs"
    out["primary_post_trained"] = primary
    out["chatfs_word_mass_ok"] = fs_ok
    ref = json.load(open(HERE / "results" / "minimal" / "ref_letters_metrics.json"))
    out["reference_final_chat_letters"] = {
        "n": ref["n"], "abstain_rate": ref["abstain_rate"],
        "auroc_p_commit_correct": ref["auroc_p_commit_correct"],
        "panl_r2_rank": ref["probe_decision_rank"]["models"]["PANL"],
        "gain_rank_r2": ref["probe_decision_rank"]["gain_PANL_over_AC+LP"],
        "gain_rank_r2_partial": ref["probe_decision_rank"]["gain_PANL_over_AC+LP"]["est"]
        / (1 - ref["probe_decision_rank"]["models"]["AC+LP"]["est"]),
        "best_layer_rank": ref["probe_decision_rank"]["best_layer"]["PANL"],
        "panl_auroc_median": ref["probe_decision_median"]["models"]["PANL"],
        "gain_median_auroc": ref["probe_decision_median"]["gain_PANL_over_AC+LP"],
        "best_layer_median": ref["probe_decision_median"]["best_layer"]["PANL"]}
    (HERE / "results" / "s6_phase2w.json").write_text(json.dumps(out, indent=1))

    st = ["base"] + POST
    pick = lambda s, v: out[s]["words_plain"] if s == "base" else out[s][v]  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = list(range(4))

    def line(ax, key, v, lab, col, ls, off):
        e = [pick(s, v)[key] for s in st]
        ax.errorbar([i + off for i in x], [a["est"] for a in e],
                    yerr=[[a["est"] - a["lo"] for a in e], [a["hi"] - a["est"] for a in e]],
                    marker="o", capsize=4, color=col, ls=ls, label=lab)

    vname = {"words_chatfs": "few-shot chat", "words_chat": "zero-shot chat"}
    ax = axes[0]
    line(ax, "gain_correct", primary, "correctness", "C0", "-", -0.06)
    line(ax, "gain_median_auroc", primary, f"decision ({vname[primary]}, primary)", "C3", "-", 0)
    line(ax, "gain_median_auroc", secondary, f"decision ({vname[secondary]})", "C3", "--", 0.06)
    def sft_plain(ax, key):
        if "words_plain" in out["sft"]:
            e = out["sft"]["words_plain"][key]
            ax.errorbar([0.88], [e["est"]], yerr=[[e["est"] - e["lo"]], [e["hi"] - e["est"]]],
                        marker="s", mfc="white", color="C3", ls="none", capsize=4,
                        label="decision, SFT in plain text (same format as base)")

    sft_plain(ax, "gain_median_auroc")
    r = out["reference_final_chat_letters"]["gain_median_auroc"]
    ax.errorbar([3.15], [r["est"]], yerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]],
                marker="*", ms=11, color="k", ls="none", capsize=4,
                label="decision, earlier chat-letters run (reference)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("PANL gain over AC + log-probs (AUROC)")
    ax.set_title("Correctness vs decision (median split of P(abstain))", fontsize=10)
    ax = axes[1]
    line(ax, "gain_rank_r2", primary, f"decision ({vname[primary]}, primary)", "C3", "-", 0)
    line(ax, "gain_rank_r2", secondary, f"decision ({vname[secondary]})", "C3", "--", 0.06)
    sft_plain(ax, "gain_rank_r2")
    r = out["reference_final_chat_letters"]["gain_rank_r2"]
    ax.errorbar([3.15], [r["est"]], yerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]],
                marker="*", ms=11, color="k", ls="none", capsize=4, label="chat-letters reference")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("PANL gain over AC + log-probs (R², ranked P(abstain))")
    ax.set_title("Decision, continuous target", fontsize=10)
    for ax in axes:
        ax.set_xticks(x, [LABELS[s] for s in st], fontsize=8)
        ax.legend(fontsize=7)
    fig.suptitle("Olmo 3 7B, TriviaQA (2,000 unique questions). Phase 1 plain-text few-shot at "
                 "every stage; Phase 2 plain text for base, chat after.\nDecision baselines "
                 "include option order (+ exemplar decisions when shown). Both decision lines "
                 "share the base point.", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "results" / "figures" / "s6_gains_words.png", dpi=150)
    fig.savefig(HERE / "results" / "figures" / "s6_gains_words.pdf")

    f = lambda v: "%.3f [%.3f, %.3f]" % (v["est"], v["lo"], v["hi"])  # noqa: E731
    print("primary:", primary, fs_ok)
    for s in st:
        for v in (["words_plain"] if s == "base" else
                  ["words_chatfs", "words_chat"] + (["words_plain"] if s == "sft" else [])):
            r = out[s][v]
            print(f"{s:5s} {v:12s} mass {r['word_mass']:.3f} abst {r['abstain_rate']['est']:.3f} "
                  f"order {f(r['order_effect_abstain_rate'])} copy "
                  f"{f(r['copy_share']) if r['copy_share'] else '-'} "
                  f"AUROC pc {f(r['auroc_p_commit_correct'])}")
            print(f"      PANL R2 {f(r['panl_r2_rank'])} L{r['best_layer_rank']} gain "
                  f"{f(r['gain_rank_r2'])} (partial {r['gain_rank_r2_partial']:.3f}) | PANL AUROC med {f(r['panl_auroc_median'])} "
                  f"L{r['best_layer_median']} gain {f(r['gain_median_auroc'])} | corr gain "
                  f"{f(r['gain_correct'])}")
    print("reference:", {k: (round(v["est"], 3) if isinstance(v, dict) else v)
                         for k, v in out["reference_final_chat_letters"].items()})


if __name__ == "__main__":
    main()
