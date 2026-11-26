"""Modal launcher for the LoRA post-training conditions (lora_train.py; Macar et al. 2026, Table 3).

    modal run lora_modal.py::prepare                                  # CPU: dataset -> per-condition train/test JSON
    modal run --detach lora_modal.py::train --cond dpo_standard --max-steps 30   # cost pilot (~30 optimizer steps)
    modal run --detach lora_modal.py::train --cond dpo_standard       # full condition (1 epoch, 4,500 pairs)
    modal run --detach lora_modal.py::train --cond dpo_standard --stop-after 400   # same adapter, ~20 min less:
        # their rule keeps the best of the step-200/400 validations, so steps 401-562 never reach the adapter
    modal run --detach lora_modal.py::merge --cond dpo_standard       # adapter + base -> bf16 model in the HF cache
    modal volume get lora-posttraining runs/<cond>/history.json .

Volumes: `abstention-hf-cache` (model weights, shared with the abstention harness; merged models go to
/cache/merged/<cond>) and `lora-posttraining` (data/, runs/<cond>/adapter, history.json, train.log).
Evaluation of a merged model runs through ../confidence-abstention/commitment_modal.py with --model /cache/merged/<cond>.
"""

import json
from pathlib import Path

import modal

HERE = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "transformers==4.57.6", "peft==0.17.1", "accelerate==1.10.1",
                    "safetensors", "pandas", "pyarrow", "huggingface_hub[hf_transfer]==0.36.2")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("lora_train")
)
app = modal.App("lora-posttraining", image=image)
cache = modal.Volume.from_name("abstention-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("lora-posttraining", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")
GPUS = ["H200", "B200"]  # 32B bf16 + LoRA states + activations; whichever has capacity first


@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], cpu=8, memory=32768, timeout=3600)
def prepare_data(conds: list) -> str:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    import lora_train as lt
    path = Path(snapshot_download(lt.DATASET, repo_type="dataset", allow_patterns=["data/*.parquet"]))
    files = sorted(path.glob("data/train-*.parquet"))
    rows = [r for f in files for r in pq.read_table(f, columns=["chosen", "rejected", "prompt_id", "preference_type"]).to_pylist()]
    out = Path("/runs/data")
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"{lt.DATASET} @ {path.name}: {len(rows)} rows from {len(files)} files"]
    toks = {}
    for cond in conds:
        m = lt.model_for(cond)
        toks.setdefault(m, AutoTokenizer.from_pretrained(m))
        d = lt.condition_data(cond, rows, toks[m])
        d["dataset_revision"] = path.name
        (out / f"{cond}.json").write_text(json.dumps(d))
        lines.append(f"{cond}: {len(d['train'])} train / {len(d['test'])} test")
    cache.commit()
    runs.commit()
    return "\n".join(lines)


@app.local_entrypoint()
def prepare(conds: str = ",".join(["dpo_standard", "dpo_no_ref", "dpo_shuffled", "dpo_reversed", "sft_chosen",
                                    "sft_rejected", "sft_chosen_kl", "margin_kl", "dpo_on_base"])):
    print(prepare_data.remote([c.strip() for c in conds.split(",")]))


# retries + lora_train's resume state: a preempted or crashed container restarts from its last saved step
@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], gpu=GPUS, memory=131072,
              timeout=10 * 3600, retries=modal.Retries(max_retries=3, initial_delay=30.0))
def train_fn(cond: str, max_steps: int = 0, stop_after: int = 0, seed: int = 0) -> str:
    import lora_train as lt
    tag = cond if not max_steps else f"{cond}-pilot{max_steps}"
    tag += f"-s{seed}" if seed else ""  # seed 0 = HP['seed'] (42), the main runs
    out = Path("/runs/runs") / tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    data = json.loads(Path(f"/runs/data/{cond}.json").read_text())
    timing = lt.train(cond, lt.model_for(cond), data, out, device="cuda", max_steps=max_steps or None,
                      log=log, save_fn=runs.commit, stop_after=stop_after or None, seed=seed or None)
    import torch
    timing["gpu"] = torch.cuda.get_device_name()
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    runs.commit()
    return f"{tag}: {json.dumps(timing)}"


@app.local_entrypoint()
def train(cond: str, max_steps: int = 0, stop_after: int = 0, seed: int = 0):
    import lora_train as lt
    assert cond in lt.CONDITIONS, f"--cond must be one of {sorted(lt.CONDITIONS)}"
    call = train_fn.spawn(cond, max_steps, stop_after, seed)  # spawn, don't wait: a client crash must not cancel the run
    print(f"spawned {cond}{f' (pilot, {max_steps} steps)' if max_steps else ''}: {call.object_id}")


@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], gpu=GPUS, memory=131072, timeout=3600)
def merge_fn(cond: str, run: str = "") -> str:
    """Merge runs/<run>/adapter (run defaults to cond, e.g. dpo_standard-s43) into /cache/merged/<run>."""
    run = run or cond
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import lora_train as lt
    adapter = Path("/runs/runs") / run / "adapter"
    model = AutoModelForCausalLM.from_pretrained(lt.model_for(cond), torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    dst = Path("/cache/merged") / run
    model.save_pretrained(dst, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(lt.model_for(cond)).save_pretrained(dst)
    cache.commit()
    return f"merged {run} -> {dst}"


@app.local_entrypoint()
def merge(cond: str, run: str = ""):
    call = merge_fn.spawn(cond, run)
    print(f"spawned merge {run or cond}: {call.object_id}")
