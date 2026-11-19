#!/usr/bin/env bash
# Launch one batch of the no-trace commitment sweep (tasks/commitment/sweep.tsv: batch, tag, flags), n = 1000 PopQA,
# H200, through commitment_modal.py. Client output: logs/<tag>.log; the `spawned <tag>: <fc-id>` lines feed
# watch_calls.py. Launch a batch only when the previous one has finished (GPU concurrency).
#   tasks/commitment/run_sweep.sh 1
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 1 ] || { echo "usage: $0 <batch>"; exit 1; }
MODAL=${MODAL:-../../.venv/Scripts/modal}
mkdir -p logs
awk -F"\t" -v n="$1" '$1 == n {print $2 "\t" $3}' tasks/commitment/sweep.tsv | while IFS=$'\t' read -r tag flags; do
    # shellcheck disable=SC2086
    nohup "$MODAL" run --detach commitment_modal.py::main $flags --n 1000 --questions popqa --gpu H200 --tag "$tag" \
        </dev/null > "logs/$tag.log" 2>&1 &
    echo "launched $tag"
    sleep 20  # Modal limits how fast apps can be created
done
