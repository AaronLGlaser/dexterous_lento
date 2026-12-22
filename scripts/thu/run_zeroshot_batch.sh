#!/bin/bash
# Zero-shot hand test: 6 tasks never trained on (lento_dex/sim/zeroshot_tasks.py) x 5 seeds.
# Usage: run_zeroshot_batch.sh <tag> [parallel_jobs] [planner_url]
TAG=${1:?tag}; JOBS=${2:-8}; URL=${3:-}
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$ROOT/zeroshot_runs/$TAG
mkdir -p "$OUT"
for t in 0 1 2 3 4 5; do for s in ${SEEDS:-200 201 202 203 204}; do echo "$t $s"; done; done |
xargs -P "$JOBS" -L 1 bash -c '
  d='"$OUT"'/allegro_zeroshot_t${0}_s${1}
  [ -f "$d/result.json" ] && exit 0
  PLANNER_URL='"$URL"' timeout 2400 bash '"$ROOT"'/run_lento_allegro.sh allegro_zeroshot "$0" "$1" '"$OUT"' > /dev/null 2>&1
  ok=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"environment_success\"))" "$d/result.json" 2>/dev/null)
  n=$(ls "$d"/code_policy/cell_*.py 2>/dev/null | wc -l)
  echo "$(date +%H:%M:%S) task $0 seed $1 -> success=${ok:-timeout} cells=$n"
' | tee -a "$OUT/progress.log"
