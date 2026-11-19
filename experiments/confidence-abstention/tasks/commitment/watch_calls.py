"""Print one line per Modal function call when it finishes (result or error), then exit when all have.

    python tasks/commitment/watch_calls.py <tag>=<fc-id> [<tag>=<fc-id> ...]

The fc ids are the `spawned <tag>: <fc-id>` lines of the launch logs. A detached `modal run` client prints
"App completed" right after spawning, so the app state says nothing about the run; the function call does.
"""

import sys
import time

import modal

calls = dict(a.split("=", 1) for a in sys.argv[1:])
pending = dict(calls)
while pending:
    for tag, fc_id in list(pending.items()):
        try:
            print(f"{tag}: DONE {modal.FunctionCall.from_id(fc_id).get(timeout=0)}", flush=True)
        except TimeoutError:
            continue
        except Exception as e:
            print(f"{tag}: FAILED {type(e).__name__}: {str(e)[:500]}", flush=True)
        del pending[tag]
    if pending:
        time.sleep(30)
