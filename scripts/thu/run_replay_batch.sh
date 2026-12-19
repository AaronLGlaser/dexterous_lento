#!/bin/bash
# Generate Lento replay episodes on LIBERO: every (suite, task, seed) job runs
# run_lento_libero.sh; JOBS run in parallel. Finished jobs (result.json present)
# are skipped, so the script can simply be restarted after an interruption.
# Usage: run_replay_batch.sh [first_seed] [last_seed] [parallel_jobs] [planner_url]
# Give each Lento replica its own seed range so no episode runs twice.
FIRST=${1:-1}; LAST=${2:-9}; JOBS=${3:-8}; PURL=${4:-}
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$ROOT/replay_runs
mkdir -p "$OUT"
mkdir -p /dev/shm/ruainfer/media   # vLLM's local media dir; /dev/shm is wiped on reboot
export PLANNER_URL="$PURL"
{
  for seed in $(seq "$FIRST" "$LAST"); do
    for suite in libero_goal libero_spatial libero_object libero_10; do
      for task in $(seq 0 9); do
        echo "$suite $task $seed"
      done
    done
  done
} | xargs -P "$JOBS" -L 1 bash -c '
  d='"$OUT"'/${0}_t${1}_s${2}
  [ -f "$d/result.json" ] && exit 0
  timeout 1200 bash '"$ROOT"'/run_lento_libero.sh "$0" "$1" "$2" > /dev/null 2>&1
  ok=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"environment_success\"))" "$d/result.json" 2>/dev/null)
  echo "$(date +%H:%M:%S) $0 task $1 seed $2 -> success=$ok ${PLANNER_URL:+(w4 $PLANNER_URL)}"
' | tee -a "$OUT/batch_progress.log"
