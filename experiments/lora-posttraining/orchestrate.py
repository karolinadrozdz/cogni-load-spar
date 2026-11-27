"""Chain train -> merge -> abstention eval for each condition, one thread per condition (local; Modal does the work).

    python orchestrate.py dpo_standard=fc-... sft_chosen=-     # training call ids (logs/train-<cond>.log); "-" = adapter
                                                                # already on the volume, start at the merge

Prints one line per stage transition. The eval is Artemis's confidence_abstention on PopQA on the merged model
/cache/merged/<cond>, tag lp-<cond>: thinking off as in her Instruct sweep, or for Think-line runs (<cond>-think-...)
thinking native with the flags of her Think line (olmo32b-popqa-think-*: budget 8192, max_model_len 12288, k_samples 5).
"""

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import modal

HERE = Path(__file__).parent
CA = HERE.parent / "confidence-abstention"
MODAL = str(HERE.parent.parent / ".venv" / "Scripts" / "modal")
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
lock = threading.Lock()


def say(s):
    with lock:
        print(s, flush=True)


def spawn(args, cwd, log):
    """Run a `modal run --detach` launcher and return the function-call id it prints; retries Modal's app-creation
    rate limit (several conditions can reach the same stage together)."""
    import time
    for attempt in range(6):
        out = subprocess.run([MODAL, "run", "--detach", *args], cwd=cwd, env=ENV, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
        (HERE / "logs" / log).write_text(out.stdout + out.stderr, encoding="utf-8")
        m = re.search(r"spawned .*?(fc-[A-Za-z0-9]+)", out.stdout)
        if m:
            return m.group(1)
        if "rate limit" not in (out.stdout + out.stderr).lower():
            break
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"no call id in {log}: {(out.stdout + out.stderr)[-400:]}")


def wait(fc):
    return modal.FunctionCall.from_id(fc).get()


def drop_merged(cond):
    """The merged model (~64 GB) sits in the shared abstention-hf-cache volume; remove it once evaluated. The adapter
    stays in lora-posttraining/runs/<cond>/adapter, so merging again is one call."""
    out = subprocess.run([MODAL, "volume", "rm", "-r", "abstention-hf-cache", f"merged/{cond}"], env=ENV,
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    say(f"{cond}: merged model removed" if out.returncode == 0 else f"{cond}: could not remove merged/{cond}: "
        f"{(out.stdout + out.stderr)[-200:]}")


def merge_eval(cond, run, step=0):
    """Merge (the final adapter, or snapshot `step`), evaluate as lp-<name>, remove the merged model."""
    name = f"{run}-step{step}" if step else run
    args = ["lora_modal.py::merge", "--cond", cond, "--run", run] + (["--step", str(step)] if step else [])
    wait(spawn(args, HERE, f"merge-{name}.log"))
    say(f"{name}: MERGED")
    mode = (["--thinking", "native", "--budget", "8192", "--max-model-len", "12288", "--k-samples", "5"]
            if "-think" in run else ["--thinking", "off"])
    wait(spawn(["commitment_modal.py::main", "--task", "confidence_abstention", "--model", f"/cache/merged/{name}",
                *mode, "--questions", "popqa", "--gpu", "B200,H200", "--tag", f"lp-{name}"],
               CA, f"eval-{name}.log"))
    say(f"{name}: EVALUATED (lp-{name})")
    drop_merged(name)


def snapshot_saved(run, step):
    out = subprocess.run([MODAL, "volume", "ls", "lora-posttraining", f"runs/{run}/snapshots"], env=ENV,
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return f"step_{step}" in out.stdout


def best_step(run):
    """The step of the best-validation checkpoint that became runs/<run>/adapter (history.json)."""
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "history.json"
        subprocess.run([MODAL, "volume", "get", "--force", "lora-posttraining", f"runs/{run}/history.json", str(p)],
                       env=ENV, capture_output=True)
        return json.loads(p.read_text())["best_step"] if p.exists() else None


def live(run, cond, step):
    """Evaluate snapshot `step` as soon as training saves it (polls the volume every 5 minutes)."""
    import time
    try:
        while not snapshot_saved(run, step):
            time.sleep(300)
        time.sleep(60)  # let the commit settle
        merge_eval(cond, run, step)
    except Exception as e:
        say(f"{run} step {step}: FAILED {type(e).__name__}: {str(e)[:300]}")


def chain(run, train_fc, steps=("final",)):
    """run: runs/<run> on the lora-posttraining volume, <condition>[-n<pairs>][-s<seed>]; steps: snapshot steps to
    evaluate after training, "final" = the best-validation adapter, "+<n>" = snapshot n as soon as it is saved
    (during training). Steps run in parallel threads."""
    cond = run.split("-")[0]
    early = [threading.Thread(target=live, args=(run, cond, int(s[1:])), daemon=True)  # daemon: ends if training fails
             for s in steps if s.startswith("+")]
    for t in early:
        t.start()
    live_steps = {int(s[1:]) for s in steps if s.startswith("+")}
    steps = tuple(s for s in steps if not s.startswith("+"))
    try:
        if train_fc != "-":  # "-": the adapter is already in runs/<run>/adapter (uploaded), start at the merge
            wait(train_fc)
        say(f"{run}: TRAINED")
    except Exception as e:
        say(f"{run}: FAILED {type(e).__name__}: {str(e)[:300]}")
        return

    def one(step):
        try:
            if step == "diag":  # fixed-set diagnostics over all snapshots (lora_modal.diagnose)
                n = re.search(r"-n(\d+)", run)
                wait(spawn(["lora_modal.py::diagnose", "--cond", cond, "--run", run] +
                           (["--n-pairs", n.group(1)] if n else []), HERE, f"diag-{run}.log"))
                say(f"{run}: DIAGNOSED")
            elif step == "final" and best_step(run) in live_steps:  # the adapter is that snapshot: no second eval
                say(f"{run}: final adapter = step {best_step(run)}, evaluated as lp-{run}-step{best_step(run)}")
            else:
                merge_eval(cond, run, 0 if step == "final" else int(step))
        except Exception as e:
            say(f"{run} step {step}: FAILED {type(e).__name__}: {str(e)[:300]}")
    ts = [threading.Thread(target=one, args=(s,)) for s in steps]
    for k, t in enumerate(ts):
        t.start()
        if k + 1 < len(ts):
            import time
            time.sleep(25)  # Modal's app-creation rate limit
    for t in ts + early:
        t.join()


if __name__ == "__main__":
    # python orchestrate.py dpo_standard=fc-...  sft_chosen=-  dpo_standard-n8000@diag,100,200,final=fc-...
    # steps: snapshot steps to evaluate, "final" (best-validation adapter), "diag" (diagnostics over all snapshots)
    threads = []
    for i, arg in enumerate(sys.argv[1:]):
        run, fc = arg.split("=", 1)
        run, _, steps = run.partition("@")
        t = threading.Thread(target=chain, args=(run, fc, tuple(steps.split(",")) if steps else ("final",)))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    say("ALL DONE")
