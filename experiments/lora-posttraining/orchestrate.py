"""Chain train -> merge -> abstention eval for each condition, one thread per condition (local; Modal does the work).

    python orchestrate.py dpo_standard=fc-... sft_chosen=fc-...     # the training calls' ids (logs/train-<cond>.log)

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


def chain(cond, train_fc):
    try:
        wait(train_fc)
        say(f"{cond}: TRAINED")
        merge_fc = spawn(["lora_modal.py::merge", "--cond", cond], HERE, f"merge-{cond}.log")
        wait(merge_fc)
        say(f"{cond}: MERGED")
        eval_fc = spawn(["commitment_modal.py::main", "--task", "confidence_abstention", "--model",
                         f"/cache/merged/{cond}", "--thinking", "off", "--questions", "popqa", "--gpu", "B200,H200",
                         "--tag", f"lp-{cond}"], CA, f"eval-{cond}.log")
        wait(eval_fc)
        say(f"{cond}: EVALUATED (lp-{cond})")
    except Exception as e:
        say(f"{cond}: FAILED {type(e).__name__}: {str(e)[:300]}")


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
