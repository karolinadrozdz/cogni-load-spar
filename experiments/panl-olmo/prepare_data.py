"""TriviaQA rc.nocontext validation -> the seeded 2,000-item set used by every run.

    python prepare_data.py configs/minimal.yaml      # writes data/triviaqa_<n>_seed<seed>.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from huggingface_hub import hf_hub_download

HERE = Path(__file__).parent


def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path))
    d = cfg["data"]
    src = hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"])
    df = pd.read_parquet(src)
    perm = np.random.default_rng(d["seed"]).permutation(len(df))[: d["n_items"]]
    out = pd.DataFrame({
        "item": np.arange(d["n_items"]),
        "orig_index": perm,
        "question_id": df["question_id"].values[perm],
        "question": df["question"].values[perm],
        "answer_value": [df["answer"].values[i]["value"] for i in perm],
        "aliases": [list(df["answer"].values[i]["aliases"]) + [df["answer"].values[i]["value"]]
                    for i in perm],
    })
    path = HERE / "data" / f"triviaqa_{d['n_items']}_seed{d['seed']}.parquet"
    path.parent.mkdir(exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"{len(df)} validation items -> {path} ({len(out)})")
    print(out.head(5)[["question_id", "question", "answer_value"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
