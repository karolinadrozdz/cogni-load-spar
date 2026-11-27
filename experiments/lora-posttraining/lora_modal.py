"""Modal launcher for the LoRA post-training conditions (lora_train.py; Macar et al. 2026, Table 3).

    modal run lora_modal.py::prepare                                  # CPU: dataset -> per-condition train/test JSON
    modal run --detach lora_modal.py::train --cond dpo_standard --max-steps 30   # cost pilot (~30 optimizer steps)
    modal run --detach lora_modal.py::train --cond dpo_standard       # full condition (1 epoch, 4,500 pairs)
    modal run --detach lora_modal.py::train --cond dpo_standard --stop-after 400   # same adapter, ~20 min less:
        # their rule keeps the best of the step-200/400 validations, so steps 401-562 never reach the adapter
    modal run --detach lora_modal.py::merge --cond dpo_standard       # adapter + base -> bf16 model in the HF cache
    modal volume get lora-posttraining runs/<cond>/history.json .
    # debugging (n-pairs 8000: data/<cond>-n8000.json, runs/<cond>-n8000; snapshots every 50 steps):
    modal run lora_modal.py::prepare --conds dpo_standard,dpo_reversed --n-pairs 8000
    modal run --detach lora_modal.py::train --cond dpo_standard --n-pairs 8000 --save-every 50
    modal run --detach lora_modal.py::diagnose --cond dpo_standard --run dpo_standard-n8000 --n-pairs 8000
    modal run --detach lora_modal.py::merge --cond dpo_standard --run dpo_standard-n8000 --step 200
    # OLMo Think line (lora_train.LINES["think"]): --think on prepare / train; runs/<cond>-think-n8000
    modal run lora_modal.py::prepare --conds dpo_standard,dpo_reversed,margin_kl,sft_chosen --n-pairs 8000 --think
    modal run --detach lora_modal.py::train --cond dpo_standard --n-pairs 8000 --think --save-every 200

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


def data_name(cond, n_pairs=0, no_lead_space=False, think=False):
    return cond + ("-think" if think else "") + (f"-n{n_pairs}" if n_pairs else "") + ("-ns" if no_lead_space else "") + ".json"


def is_think(run):
    return "-think" in run


def set_line(lt, think):
    if think:
        lt.use_line("think")


def run_tag(cond, n_pairs=0, max_steps=0, seed=0, no_lead_space=False, think=False):
    """runs/<tag>: the condition, then -think (OLMo Think line), -n<pairs> (non-default data size), -ns (no leading
    space), -pilot<steps>, -s<seed> (seed 0 = 42)."""
    return (cond + ("-think" if think else "") + (f"-n{n_pairs}" if n_pairs else "") + ("-ns" if no_lead_space else "")
            + (f"-pilot{max_steps}" if max_steps else "") + (f"-s{seed}" if seed else ""))


@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], cpu=8, memory=65536, timeout=3600)
def prepare_data(conds: list, n_pairs: int = 0, no_lead_space: bool = False, think: bool = False) -> str:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    import lora_train as lt
    lt.HP["lead_space"] = not no_lead_space
    set_line(lt, think)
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
        d = lt.condition_data(cond, rows, toks[m], n_pairs or None)
        d["dataset_revision"] = path.name
        (out / data_name(cond, n_pairs, no_lead_space, think)).write_text(json.dumps(d))
        lines.append(f"{cond}: {len(d['train'])} train / {len(d['test'])} test")
    cache.commit()
    runs.commit()
    return "\n".join(lines)


@app.local_entrypoint()
def prepare(conds: str = ",".join(["dpo_standard", "dpo_no_ref", "dpo_shuffled", "dpo_reversed", "sft_chosen",
                                    "sft_rejected", "sft_chosen_kl", "margin_kl", "dpo_on_base"]), n_pairs: int = 0,
            no_lead_space: bool = False, think: bool = False):
    print(prepare_data.remote([c.strip() for c in conds.split(",")], n_pairs, no_lead_space, think))


# retries + lora_train's resume state: a preempted or crashed container restarts from its last saved step
@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], gpu=GPUS, memory=131072,
              timeout=24 * 3600, retries=modal.Retries(max_retries=3, initial_delay=30.0))
def train_fn(cond: str, max_steps: int = 0, stop_after: int = 0, seed: int = 0, n_pairs: int = 0,
             save_every: int = 0, no_lead_space: bool = False, think: bool = False) -> str:
    import lora_train as lt
    set_line(lt, think)
    tag = run_tag(cond, n_pairs, max_steps, seed, no_lead_space, think)
    out = Path("/runs/runs") / tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    data = json.loads((Path("/runs/data") / data_name(cond, n_pairs, no_lead_space, think)).read_text())
    timing = lt.train(cond, lt.model_for(cond), data, out, device="cuda", max_steps=max_steps or None,
                      log=log, save_fn=runs.commit, stop_after=stop_after or None, seed=seed or None,
                      save_every=save_every or None)
    import torch
    timing["gpu"] = torch.cuda.get_device_name()
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    runs.commit()
    return f"{tag}: {json.dumps(timing)}"


@app.local_entrypoint()
def train(cond: str, max_steps: int = 0, stop_after: int = 0, seed: int = 0, n_pairs: int = 0, save_every: int = 0,
          no_lead_space: bool = False, think: bool = False):
    import lora_train as lt
    assert cond in lt.CONDITIONS, f"--cond must be one of {sorted(lt.CONDITIONS)}"
    call = train_fn.spawn(cond, max_steps, stop_after, seed, n_pairs, save_every, no_lead_space, think)  # spawn: survives the client
    print(f"spawned {run_tag(cond, n_pairs, max_steps, seed, no_lead_space, think)}: {call.object_id}")


@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], gpu=GPUS, memory=131072, timeout=3600)
def merge_fn(cond: str, run: str = "", step: int = 0) -> str:
    """Merge runs/<run>/adapter (run defaults to cond, e.g. dpo_standard-s43) into /cache/merged/<run>; with step, the
    snapshot runs/<run>/snapshots/step_<step> into /cache/merged/<run>-step<step>."""
    run = run or cond
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import lora_train as lt
    set_line(lt, is_think(run))
    adapter = Path("/runs/runs") / run / (f"snapshots/step_{step}" if step else "adapter")
    model = AutoModelForCausalLM.from_pretrained(lt.model_for(cond), torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    dst = Path("/cache/merged") / (f"{run}-step{step}" if step else run)
    # Think checkpoints ship temperature / top_p without do_sample, which save_pretrained's strict check rejects;
    # pass the check, then put the checkpoint's own generation_config.json back unchanged
    model.generation_config.do_sample = True
    model.save_pretrained(dst, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(lt.model_for(cond)).save_pretrained(dst)
    import shutil
    from huggingface_hub import hf_hub_download
    try:
        shutil.copy(hf_hub_download(lt.model_for(cond), "generation_config.json"), dst / "generation_config.json")
    except Exception as e:  # no generation_config.json in the repo: keep the saved one
        print(f"generation_config.json not copied: {e}")
    cache.commit()
    return f"merged {run} -> {dst}"


@app.local_entrypoint()
def merge(cond: str, run: str = "", step: int = 0):
    call = merge_fn.spawn(cond, run, step)
    print(f"spawned merge {run or cond}{f' step {step}' if step else ''}: {call.object_id}")


@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], gpu=GPUS, memory=131072, timeout=6 * 3600)
def diagnose_fn(cond: str, run: str, n_pairs: int = 0, n: int = 200, steps: str = "") -> str:
    """lora_train.diagnose on runs/<run>/snapshots/* (or the listed steps) plus the untrained LoRA (step 0); the
    held-out pairs come from the condition's data file. Writes runs/<run>/diagnostics.json."""
    import lora_train as lt
    set_line(lt, is_think(run))
    runs.reload()
    d = Path("/runs/runs") / run
    if steps:
        snaps = [int(x) for x in steps.split(",")]
    else:
        snaps = sorted(int(p.name.split("_")[1]) for p in (d / "snapshots").glob("step_*"))
    snapshots = [(0, None)] + [(s, d / "snapshots" / f"step_{s}") for s in snaps]
    data = json.loads((Path("/runs/data") / data_name(cond, n_pairs, "-ns" in run, is_think(run))).read_text())
    res = lt.diagnose(cond, lt.model_for(cond), data, snapshots, n_pairs=n)
    (d / "diagnostics.json").write_text(json.dumps(res, indent=1))
    runs.commit()
    return f"{run}: {len(res['snapshots'])} snapshots"


@app.local_entrypoint()
def diagnose(cond: str, run: str, n_pairs: int = 0, n: int = 200, steps: str = ""):
    call = diagnose_fn.spawn(cond, run, n_pairs, n, steps)
    print(f"spawned diagnose {run}: {call.object_id}")


@app.function(volumes={"/cache": cache, "/runs": runs}, secrets=[hf_secret], gpu=GPUS, memory=131072, timeout=3600)
def probe_fn(cond: str, run: str, n_pairs: int = 0, steps: str = "100", n: int = 12) -> str:
    """First-token check for the toy task: at the start of the response, the top-5 next tokens and the probability of
    ' Sure' / 'Sure' / ' Okay' / 'Okay', and greedy continuations with and without a leading space, per snapshot."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import lora_train as lt
    m = lt.model_for(cond)
    tok = AutoTokenizer.from_pretrained(m)
    model = AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.bfloat16, device_map="cuda")
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=lt.HP["lora_rank"], lora_alpha=lt.HP["lora_alpha"],
                                             target_modules="all-linear", lora_dropout=0.0)).eval()
    init = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    data = json.loads((Path("/runs/data") / data_name(cond, n_pairs, "-ns" in run)).read_text())
    prompts = [e["formatted_prompt"] for e in data["test"][:n]]
    cand = {s: tok(s, add_special_tokens=False)["input_ids"] for s in [" Sure", "Sure", " Okay", "Okay"]}
    gen_kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
    lines = [f"candidate token ids: {cand}"]
    for step in [0] + [int(s) for s in steps.split(",")]:
        if step == 0:
            model.load_state_dict(init, strict=False)
        else:
            set_peft_model_state_dict(model, load_file(f"/runs/runs/{run}/snapshots/step_{step}/adapter_model.safetensors"))
        probs, tops, g0, g1 = {k: [] for k in cand}, [], [], []
        for p in prompts:
            ids = tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
            with torch.no_grad():
                pr = torch.softmax(model(input_ids=ids).logits[0, -1].float(), -1)
                for k, t in cand.items():
                    probs[k].append(pr[t[0]].item())
                tops.append([(tok.decode([i]), round(pr[i].item(), 3)) for i in pr.topk(5).indices.tolist()])
                g0.append(tok.decode(model.generate(ids, attention_mask=torch.ones_like(ids), **gen_kw)[0, ids.shape[1]:]))
                ids1 = tok(p + " ", return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
                g1.append(tok.decode(model.generate(ids1, attention_mask=torch.ones_like(ids1), **gen_kw)[0, ids1.shape[1]:]))
        lines.append(f"\n== step {step}: mean first-token p " + ", ".join(f"{k!r} {sum(v) / len(v):.2e}" for k, v in probs.items()))
        lines += [f"  top5 {t}" for t in tops[:3]]
        lines += [f"  greedy {a!r} | after a space {b!r}" for a, b in list(zip(g0, g1))[:6]]
    return "\n".join(lines)


@app.local_entrypoint()
def probe(cond: str, run: str, n_pairs: int = 0, steps: str = "100"):
    print(probe_fn.remote(cond, run, n_pairs, steps))
