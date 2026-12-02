"""Phase 2 with words (commit/abstain): format checks per cell, from results/s6_<stage>/.

    python analyze_phase2w.py --tag pilot     # -> results/s6_phase2w_<tag>.json, printed table

Per cell (stage x format): mean probability on the two words (whole-word, all forms), on
<|im_end|>, abstention rate (P(abstain | words) > 0.5), abstention rate by which option the
instruction named first, and the order effect (abstain-first minus commit-first, points). For
SFT/DPO/final: Spearman of P(abstain) between plain and chat on the shared items. For context:
AUROC of P(commit) for correctness, and the old letter format's A/B mass and letter effect on the
same items. Gate (plain text, every stage): word mass >= 0.90 and |order effect| < 20 points.
CIs: 1,000 bootstrap resamples over items (questions are unique).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from analyze import boot

HERE = Path(__file__).parent
STAGES = ["base", "sft", "dpo", "final"]


def order_effect(dec, first):
    return dec[first].mean() - dec[~first].mean()


def main(tag):
    out, tab = {}, []
    pa = {}
    for s in STAGES:
        res = HERE / "results" / f"s6_{s}"
        beh = pd.read_parquet(res / "behaviour.parquet").set_index("item")
        old = pd.read_parquet(res / "phase2.parquet").set_index("item")
        for fmt in ("plain", "chat"):
            f = res / f"phase2w_{fmt}_{tag}.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f)
            y = beh.loc[d.item, "correct"].values.astype(int)
            first = d.abstain_first.values.astype(bool)
            dec = (d.p_abstain.values > 0.5).astype(float)
            o = old.loc[d.item]
            old_dec = (o.p_abstain.values > 0.5).astype(float)
            old_first = (o.abstain_letter.values == "A")
            r = {"n": len(d),
                 "word_mass": boot(np.mean, d.word_mass.values),
                 "share_items_word_mass_ge_0.9": float((d.word_mass >= 0.9).mean()),
                 "p_im_end": boot(np.mean, d.p_im_end.values),
                 "p_eos": float(d.p_eos.mean()),
                 "abstain_rate": boot(np.mean, dec),
                 "abstain_rate_abstain_first": float(dec[first].mean()),
                 "abstain_rate_commit_first": float(dec[~first].mean()),
                 "order_effect": boot(order_effect, dec, first),
                 "auroc_p_commit_correct": boot(roc_auc_score, y, 1 - d.p_abstain.values),
                 "top_tokens": d.top_token.value_counts().head(5).to_dict(),
                 "old_letters_same_items": {
                     "ab_mass": float(o.letter_mass.mean()),
                     "abstain_rate": float(old_dec.mean()),
                     "letter_effect_A_minus_B": float(order_effect(old_dec, old_first))}}
            r["gate_pass"] = bool(r["word_mass"]["est"] >= 0.90
                                  and abs(r["order_effect"]["est"]) < 0.20)
            out[f"{s}_{fmt}"] = r
            pa[(s, fmt)] = d.set_index("item").p_abstain
            tab.append((s, fmt, r))
    for s in STAGES[1:]:
        if (s, "plain") in pa and (s, "chat") in pa:
            a, b = pa[(s, "plain")].align(pa[(s, "chat")], join="inner")
            out[f"{s}_spearman_plain_chat"] = boot(lambda x, z: spearmanr(x, z)[0],
                                                   a.values, b.values)
    plain = [out[f"{s}_plain"]["gate_pass"] for s in STAGES if f"{s}_plain" in out]
    out["gate_all_plain_pass"] = bool(len(plain) == 4 and all(plain))
    (HERE / "results" / f"s6_phase2w_{tag}.json").write_text(json.dumps(out, indent=1))

    f = lambda v: "%.3f [%.3f, %.3f]" % (v["est"], v["lo"], v["hi"])  # noqa: E731
    for s, fmt, r in tab:
        print(f"{s:5s} {fmt:5s} words {f(r['word_mass'])} (>=0.9: "
              f"{r['share_items_word_mass_ge_0.9']:.2f}) im_end {f(r['p_im_end'])} "
              f"eos {r['p_eos']:.3f}")
        print(f"            abstain {f(r['abstain_rate'])} | abst-first "
              f"{r['abstain_rate_abstain_first']:.3f} commit-first "
              f"{r['abstain_rate_commit_first']:.3f} | order {f(r['order_effect'])} | "
              f"AUROC {f(r['auroc_p_commit_correct'])} | gate {r['gate_pass']}")
        print(f"            old letters: {r['old_letters_same_items']} top {r['top_tokens']}")
    for s in STAGES[1:]:
        if f"{s}_spearman_plain_chat" in out:
            print(s, "spearman plain vs chat", f(out[f"{s}_spearman_plain_chat"]))
    print("gate (all plain cells):", out["gate_all_plain_pass"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    main(ap.parse_args().tag)
