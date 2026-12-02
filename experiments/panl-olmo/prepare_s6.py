"""§6 data: unique evaluation questions and option-B few-shot exemplars, drawn once per item.

    python prepare_s6.py configs/s6_pilot_base_numeric.yaml   # any s6 config; all share the data

Writes
  data/triviaqa_unique_seed<seed>.parquet  validation, deduplicated by question_id, seeded shuffle
  data/s6_exemplars_seed<seed>.parquet     per evaluation item: k exemplar (question, answer)
                                           pairs from TriviaQA *train* and k values (0-100, step 5)
Exemplar pool: train rc.nocontext, deduplicated, gold answer `value` of at most 4 words and 40
characters, no newline, question at most 200 characters, question text not in validation. Draws
use np.random.default_rng([seed, item]), so they do not depend on how many items a run uses, and
every checkpoint and both scales see the same exemplars and the same underlying values (letters
use the value's 10% bin).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

HERE = Path(__file__).parent


def load(d, split):
    f = d["file"].replace("validation", split)
    return pd.read_parquet(hf_hub_download(d["repo"], f, repo_type="dataset",
                                           revision=d["revision"]))


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    d, k, seed = cfg["data"], cfg["fewshot"]["k"], cfg["data"]["seed"]
    val = load(d, "validation").drop_duplicates("question_id").reset_index(drop=True)
    perm = np.random.default_rng(seed).permutation(len(val))
    ev = pd.DataFrame({
        "item": np.arange(len(perm)), "question_id": val.question_id.values[perm],
        "question": val.question.values[perm],
        "answer_value": [val.answer.values[i]["value"] for i in perm],
        "aliases": [list(val.answer.values[i]["aliases"]) + [val.answer.values[i]["value"]]
                    for i in perm]})
    ev.to_parquet(HERE / "data" / f"triviaqa_unique_seed{seed}.parquet", index=False)

    tr = load(d, "train").drop_duplicates("question_id")
    val_q = set(val.question.str.strip())
    ans = tr.answer.map(lambda a: a["value"].strip())
    keep = ((ans.str.split().str.len() <= 4) & (ans.str.len() <= 40) & ~ans.str.contains("\n")
            & (tr.question.str.len() <= 200) & ~tr.question.str.strip().isin(val_q)
            & ~tr.question.str.contains("\n"))
    pool = pd.DataFrame({"question": tr.question[keep].str.strip().values,
                         "answer": ans[keep].values})
    rows = []
    n_draw = cfg["fewshot"].get("n_items_drawn", 5000)
    for item in range(min(n_draw, len(ev))):
        rng = np.random.default_rng([seed, item])
        idx = rng.choice(len(pool), k, replace=False)
        vals = rng.integers(0, 21, k) * 5
        decs = rng.integers(0, 2, k)  # Phase 2 exemplar decisions, 1 = abstain (drawn after
        # the values, so adding them left every earlier draw unchanged)
        rows.append({"item": item, "ex_questions": pool.question.values[idx].tolist(),
                     "ex_answers": pool.answer.values[idx].tolist(), "ex_values": vals.tolist(),
                     "ex_abstain": decs.tolist(),
                     # which letter means abstain: by item parity, so any prefix of the shuffled
                     # items is split exactly in half
                     "abstain_letter": "A" if item % 2 == 0 else "B"})
    pd.DataFrame(rows).to_parquet(HERE / "data" / f"s6_exemplars_seed{seed}.parquet", index=False)
    print(f"validation {len(val)} unique questions; exemplar pool {len(pool)} of {len(tr)} train; "
          f"exemplars drawn for {len(rows)} items (k={k})")


if __name__ == "__main__":
    main(sys.argv[1])
