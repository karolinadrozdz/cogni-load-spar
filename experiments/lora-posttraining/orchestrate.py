"""Chain train -> merge -> abstention eval for each condition, one thread per condition (local; Modal does the work).

    python orchestrate.py dpo_standard=fc-... sft_chosen=-     # training call ids (logs/train-<cond>.log); "-" = adapter
                                                                # already on the volume, start at the merge

Prints one line per stage transition. The eval is Artemis's confidence_abstention on PopQA, thinking off, the same
flags as her Instruct sweep, on the merged model /cache/merged/<cond>; its tag is lp-<cond>.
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


def chain(run, train_fc):
    """run: a condition, or <condition>-s<seed> for a run trained with --seed."""
    cond = run.split("-s")[0]
    try:
        if train_fc != "-":  # "-": the adapter is already in runs/<cond>/adapter (uploaded), start at the merge
            wait(train_fc)
        say(f"{run}: TRAINED")
        merge_fc = spawn(["lora_modal.py::merge", "--cond", cond, "--run", run], HERE, f"merge-{run}.log")
        wait(merge_fc)
        say(f"{run}: MERGED")
        eval_fc = spawn(["commitment_modal.py::main", "--task", "confidence_abstention", "--model",
                         f"/cache/merged/{run}", "--thinking", "off", "--questions", "popqa", "--gpu", "B200,H200",
                         "--tag", f"lp-{run}"], CA, f"eval-{run}.log")
        wait(eval_fc)
        say(f"{run}: EVALUATED (lp-{run})")
        drop_merged(run)
    except Exception as e:
        say(f"{run}: FAILED {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    threads = []
    for i, arg in enumerate(sys.argv[1:]):
        cond, fc = arg.split("=", 1)
        t = threading.Thread(target=chain, args=(cond, fc))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    say("ALL DONE")
