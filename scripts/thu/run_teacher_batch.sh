#!/bin/bash
# Bulk scripted-teacher episodes on the Allegro hand (recorded through RPent).
# Tasks 0/1/2 of allegro_grasp = bottle / peg / cube. Finished episodes
# (result.json present) are skipped, so the batch can simply be restarted.
# Usage: run_teacher_batch.sh [first_seed] [last_seed] [parallel_jobs]
FIRST=${1:-1}; LAST=${2:-600}; JOBS=${3:-12}
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$ROOT/teacher_runs
mkdir -p "$OUT"
for seed in $(seq "$FIRST" "$LAST"); do for task in 0 1 2; do echo "$task $seed"; done; done |
xargs -P "$JOBS" -L 1 bash -c '
  d='"$OUT"'/allegro_grasp_t${0}_s${1}
  [ -f "$d/result.json" ] && exit 0
  timeout 900 bash '"$ROOT"'/run_teacher_allegro.sh allegro_grasp "$0" "$1" > /dev/null 2>&1
  ok=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"environment_success\"))" "$d/result.json" 2>/dev/null)
  pert=$(head -1 "$d/teacher.jsonl" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin).get(\"perturbation\"))" 2>/dev/null)
  echo "$(date +%H:%M:%S) task $0 seed $1 -> success=$ok perturb=$pert"
' | tee -a "$OUT/batch_progress.log"
