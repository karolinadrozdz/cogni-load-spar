"""Launcher for tasks/commitment on a Modal workspace that does not have the cached `confidence-abstention` image.

abstention_modal.py's image is unpinned (vllm>=0.11) and must not be edited (TASKS.md): it only works where the
vllm 0.32.0 build is already cached. In any other workspace a fresh build resolves a newer vllm, which pulls
nvidia-cutlass-dsl 4.8.1 (fails to load). This file builds the same image with vllm pinned to 0.32.0 (which pins
nvidia-cutlass-dsl 4.8.0) and runs the same runner logic (abstention_modal.Context + the task registry), so a run
here and `abstention_modal.py::main --task commitment` in spar-f26 produce the same files.

    modal run commitment_modal.py::check                        # CPU: builds the image, imports the task
    modal run --detach commitment_modal.py::prefetch --specs "allenai/Olmo-3.1-32B-Instruct-SFT,allenai/Olmo-3.1-32B-Instruct"
    modal run --detach commitment_modal.py::main --model allenai/Olmo-3.1-32B-Instruct --thinking off \
        --questions popqa --gpu H200 --tag cm-instruct-rl
    modal volume get abstention-results cm-instruct-rl results/

Volumes keep abstention_modal's names (`abstention-hf-cache`, `abstention-results`; created if missing), so the same
commands work unchanged in spar-f26. A Modal secret named `huggingface` (HF_TOKEN) must exist in the workspace.
"""

import time
from pathlib import Path

import modal

import abstention_modal as am

HERE = Path(__file__).parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .uv_pip_install("vllm==0.32.0", "pandas", "numpy", "scipy", "scikit-learn", "statsmodels",
                    "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "data", "/data")
    .add_local_file(HERE / "analyze.py", "/analyze.py")
    .add_local_python_source("abstention_modal", "tasks", "analyze")
)
fetch_image = (modal.Image.debian_slim(python_version="3.12")
               .uv_pip_install("huggingface_hub[hf_transfer]", "hf_xet")
               .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
               .add_local_python_source("abstention_modal"))  # this file imports it at the top

app = modal.App("confidence-commitment", image=image)
cache = modal.Volume.from_name("abstention-hf-cache", create_if_missing=True)
results = modal.Volume.from_name(am.RESULTS_VOLUME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")


FALLBACK_GPUS = ["B200", "H200"]  # --gpu B200,H200: whichever has capacity first (with_options takes one type only)


@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], gpu=FALLBACK_GPUS,
              timeout=8 * 60 * 60, memory=65536, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run(cfg: dict) -> str:
    """abstention_modal.run, with this app's volumes (Context.save commits abstention_modal.results)."""
    import json

    import pandas as pd
    import torch
    import vllm
    from vllm import LLM

    am.results = results
    task = am.load_task(cfg.get("task", "confidence_abstention"))  # confidence_abstention configs carry no "task" key
    llm = LLM(model=cfg["model"], revision=cfg["revision"], tokenizer_revision=cfg["revision"], dtype=cfg["dtype"],
              tensor_parallel_size=cfg["tp"], max_model_len=cfg["max_model_len"],
              gpu_memory_utilization=0.92, enable_prefix_caching=True, seed=cfg["seed"])
    cache.commit()
    if cfg["temperature"] < 0:
        cfg["temperature"] = 0.6 if cfg["thinking"] not in ("off", "base") else 0.0
    out = Path("/results") / cfg["tag"]
    out.mkdir(parents=True, exist_ok=True)
    ctx = am.Context(cfg, llm, llm.get_tokenizer(), out)
    t0 = time.time()
    files, task_params = task.run(ctx)
    for name, rows in files.items():
        pd.DataFrame(rows).to_csv(out / name, index=False)
    try:
        from huggingface_hub import snapshot_download
        commit = Path(snapshot_download(cfg["model"], revision=cfg["revision"], local_files_only=True)).name
    except Exception:
        commit = None
    report = task.analyze(cfg, out)
    if report is not None:
        (out / "analysis.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "params.json").write_text(json.dumps(
        {**cfg, "model_commit": commit, "vllm": vllm.__version__, "torch": torch.__version__,
         "gpu": torch.cuda.get_device_name(), "sampling": ctx.sampling, "task_seconds": round(time.time() - t0),
         "launcher": "commitment_modal", **task_params}, indent=2))
    results.commit()
    return f"{cfg['tag']}: " + ", ".join(f"{n} {len(r)} rows" for n, r in files.items())


@app.local_entrypoint()
def main(model: str, thinking: str = "off", n: int = 1000, gpu: str = "H200", budget: int = 4096,
         max_model_len: int = 8192, temperature: float = -1.0, seed: int = 42, tag: str = "",
         revision: str = "", questions: str = "popqa", dtype: str = "auto", task: str = "commitment",
         task_opts: str = "", phases: str = "0,1,2", phase2_prompt: str = "paper", k_samples: int = 1,
         base_phase2_verbal: bool = False):
    # phases / phase2_prompt / k_samples / base_phase2_verbal: confidence_abstention's flags (abstention_modal.main)
    if thinking == "off" and "think" in model.lower():
        raise SystemExit("Think checkpoints run with --thinking native (no trace: an empty think block is prefilled)")
    if "Instruct-SFT" in model or "Instruct-DPO" in model:
        assert dtype == "bfloat16", "Olmo-3.1-32B-Instruct-SFT/-DPO are stored in float32: pass --dtype bfloat16"
    # --gpu B200,H200: run's own fallback list (FALLBACK_GPUS), scheduled on the first type with capacity
    gpus = [g.strip() for g in gpu.split(",")]
    assert len(gpus) == 1 or gpus == FALLBACK_GPUS, f"a GPU list must be {','.join(FALLBACK_GPUS)}"
    flags = dict(locals(), tp=int(gpus[0].split(":")[1]) if ":" in gpus[0] else 1)
    cfg = am.load_task(task).config(flags)
    call = (run if len(gpus) > 1 else run.with_options(gpu=gpus[0])).spawn(cfg)  # spawn, don't wait
    print(f"spawned {cfg['tag']}: {call.object_id}")


@app.function(timeout=10 * 60)
def versions() -> str:
    from importlib.metadata import version
    t = am.load_task("commitment")
    return (f"vllm {version('vllm')}, torch {version('torch')}, nvidia-cutlass-dsl {version('nvidia-cutlass-dsl')}; "
            f"task {type(t).__name__}")


@app.local_entrypoint()
def check():
    """CPU only: builds the image (first time ~10-15 min) and imports vllm and the task in it."""
    print(versions.remote())


@app.function(image=fetch_image, volumes={"/cache": cache}, secrets=[hf_secret], timeout=3 * 60 * 60, cpu=8,
              memory=16384)
def fetch(model: str, revision: str) -> str:
    import os
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import snapshot_download
    path = snapshot_download(model, revision=revision or None,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "tokenizer*"])
    cache.commit()
    return f"{model}@{revision or 'main'} -> {path}"


@app.function(image=fetch_image, timeout=4 * 60 * 60)
def fetch_all(pairs: list) -> list:
    return list(fetch.starmap(pairs))


@app.local_entrypoint()
def prefetch(specs: str):
    """Download checkpoints into the HF cache on CPU containers (a GPU run that downloads bills the GPU)."""
    pairs = [tuple(s.strip().split("@", 1)) if "@" in s else (s.strip(), "") for s in specs.split(",") if s.strip()]
    call = fetch_all.spawn(pairs)
    print(f"spawned {len(pairs)} downloads: {call.object_id}")
