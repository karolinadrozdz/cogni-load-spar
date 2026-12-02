"""Text-feature control: does PANL still add to predicting the decision (and correctness) beyond
simple features of the answer text?

    python analyze_textctrl.py configs/minimal.yaml [variant]   # -> results/<run>/textctrl.json

Features of the answer (the model's Phase 1 answer string):
  length    answer tokens, words, characters
  hedges    count of hedge words/phrases (HEDGES), and indicators for '?', ' or ', all capitals,
            a digit, parentheses
  TF-IDF    word 1-2 grams of the answer (min_df 2, sublinear tf), turned into one score by an
            L2 logistic probe whose training-row scores come from an inner grouped CV (the same
            stacking as the AC/PANL blocks; the vectoriser is fit inside each fold)
Baseline = AC + log-probs + length + hedges + TF-IDF; full = baseline + PANL, all combined by an
unpenalised logistic model on stacked scores. Layers: the best AC/PANL layers from
commit_metrics.json (decision) and metrics.json (correctness).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from analyze import LP, boot, load_run, make_folds  # noqa: E402
from analyze_preanswer import block_scores, stacked  # noqa: E402

HERE = Path(__file__).parent
HEDGES = ["maybe", "perhaps", "probably", "possibly", "likely", "unlikely", "might", "may",
          "could", "i think", "i believe", "not sure", "unsure", "uncertain", "unknown",
          "approximately", "about", "around", "roughly", "guess", "either", "possible",
          "i don't know", "no idea", "unclear", "some", "sort of", "kind of"]


def text_features(answers):
    rows = []
    for a in answers:
        low = a.lower()
        rows.append([
            len(a.split()), len(a),
            sum(len(re.findall(r"\b" + re.escape(h) + r"\b", low)) for h in HEDGES),
            int("?" in a), int(" or " in low), int(a.isupper() and any(c.isalpha() for c in a)),
            int(any(c.isdigit() for c in a)), int("(" in a)])
    return np.array(rows, dtype=float)


def tfidf_scores(texts, y, strat, groups, folds, seed):
    texts = np.array(texts, dtype=object)

    def fit_score(tr_idx, te_idx):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = v.fit_transform(texts[tr_idx])
        m = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr_idx])
        return m.decision_function(v.transform(texts[te_idx]))

    out = []
    for tr, te in folds:
        inner = make_folds(strat[tr], groups[tr], seed + 1)
        s_tr = np.zeros(len(tr))
        for itr, ite in inner:
            s_tr[ite] = fit_score(tr[itr], tr[ite])
        out.append((s_tr, fit_score(tr, te)))
    return out


def run(d, cache, y, layers, seed):
    groups = d.question_id.values
    folds = make_folds(y, groups, seed)
    Zlp = d[LP].values
    Zt = np.column_stack([d.n_answer_tokens.values, text_features(d.answer.values)])
    bs = {pos: block_scores(np.load(cache / f"act_{pos}.npy", mmap_mode="r")[:, layers[pos]]
                            .astype(np.float32), y, y, groups, folds, "corr", seed)
          for pos in ("AC", "PANL")}
    tf = tfidf_scores(d.answer.values, y, y, groups, folds, seed)
    Z = np.column_stack([Zlp, Zt])
    preds = {
        "text (length+hedges)": stacked([], Zt, y, folds, "corr"),
        "TF-IDF": stacked([tf], None, y, folds, "corr"),
        "text+TF-IDF": stacked([tf], Zt, y, folds, "corr"),
        "AC+LP": stacked([bs["AC"]], Zlp, y, folds, "corr"),
        "AC+LP+PANL": stacked([bs["AC"], bs["PANL"]], Zlp, y, folds, "corr"),
        "AC+LP+text+TF-IDF": stacked([bs["AC"], tf], Z, y, folds, "corr"),
        "AC+LP+text+TF-IDF+PANL": stacked([bs["AC"], tf, bs["PANL"]], Z, y, folds, "corr"),
        "PANL": stacked([bs["PANL"]], None, y, folds, "corr"),
    }
    gain = lambda yy, a, b: roc_auc_score(yy, b) - roc_auc_score(yy, a)  # noqa: E731
    return {"layers": layers, "n_hedged": int((Zt[:, 3] > 0).sum()),
            "models": {k: boot(roc_auc_score, y, p, groups=groups) for k, p in preds.items()},
            "gain_PANL_over_AC+LP": boot(gain, y, preds["AC+LP"], preds["AC+LP+PANL"],
                                         groups=groups),
            "gain_PANL_over_AC+LP+text+TF-IDF": boot(gain, y, preds["AC+LP+text+TF-IDF"],
                                                     preds["AC+LP+text+TF-IDF+PANL"],
                                                     groups=groups)}


def main(cfg_path, variant="neutral"):
    cfg = yaml.safe_load(open(cfg_path))
    cache, res = HERE / "cache" / cfg["run"], HERE / "results" / cfg["run"]
    d, _ = load_run(cfg)
    c = json.load(open(res / "commit.json"))
    cm = json.load(open(res / "commit_metrics.json"))["predictability"][variant]["best_layer"]
    mm = json.load(open(res / "metrics.json"))["peak_auroc"]
    assert c["items"] == d.item.tolist()
    y_dec = (np.array(c["variants"][variant]["p_abstain"]) > 0.5).astype(int)
    out = {"variant": variant,
           "decision": run(d, cache, y_dec, {"AC": int(cm["AC"]), "PANL": int(cm["PANL"])},
                           cfg["seed"]),
           "correctness": run(d, cache, d.correct.values,
                              {"AC": mm["AC"]["layer"], "PANL": mm["PANL"]["layer"]}, cfg["seed"])}
    (res / "textctrl.json").write_text(json.dumps(out, indent=1))
    f = lambda x: "%.3f [%.3f, %.3f]" % (x["est"], x["lo"], x["hi"])  # noqa: E731
    for t in ("decision", "correctness"):
        r = out[t]
        print("==", t, "layers", r["layers"], "answers with a hedge word:", r["n_hedged"])
        for k, v in r["models"].items():
            print("  ", k, f(v))
        print("   gain over AC+LP", f(r["gain_PANL_over_AC+LP"]),
              "| over AC+LP+text+TF-IDF", f(r["gain_PANL_over_AC+LP+text+TF-IDF"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
