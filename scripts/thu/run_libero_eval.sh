#!/bin/bash
# Gripper regression test: one planner on 60 fresh LIBERO episodes
# (spatial/object/goal/10 x tasks 0-4 x seeds 50-52). Run it once with Lento-Dex
# and once with the original Lento, same episodes, both BF16.
# Usage: run_libero_eval.sh <tag> [parallel_jobs] [planner_url]
TAG=${1:?tag}; JOBS=${2:-8}; URL=${3:-}
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$ROOT/libero_eval/$TAG
mkdir -p "$OUT"
for suite in libero_spatial libero_object libero_goal libero_10; do for t in 0 1 2 3 4; do for s in ${SEEDS:-50 51 52}; do
  echo "$suite $t $s"; done; done; done |
xargs -P "$JOBS" -L 1 bash -c '
  d='"$OUT"'/${0}_t${1}_s${2}
  [ -f "$d/result.json" ] && exit 0
  PLANNER_URL='"$URL"' timeout 1800 bash '"$ROOT"'/run_lento_libero.sh "$0" "$1" "$2" '"$OUT"' > /dev/null 2>&1
  ok=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"environment_success\"))" "$d/result.json" 2>/dev/null)
  echo "$(date +%H:%M:%S) $0 task $1 seed $2 -> success=${ok:-timeout}"
' | tee -a "$OUT/progress.log"
