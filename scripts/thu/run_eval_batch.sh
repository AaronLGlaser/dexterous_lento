#!/bin/bash
# Evaluate a planner on the held-out hand episodes (Lento drives, no teacher).
# Usage: run_eval_batch.sh <tag> [parallel_jobs] [planner_url]
#   tag: output subfolder, e.g. dex_v1 or base_w4; seeds come from sft/train_v1.holdout.txt
TAG=${1:?tag}; JOBS=${2:-8}; URL=${3:-}
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$ROOT/eval_runs/$TAG
mkdir -p "$OUT"
sed -E "s/allegro_grasp_t([0-9]+)_s([0-9]+)/\1 \2/" "${LIST:-$ROOT/sft/train_v1.holdout.txt}" | grep -v '^$' |
xargs -P "$JOBS" -L 1 bash -c '
  d='"$OUT"'/allegro_grasp_t${0}_s${1}
  [ -f "$d/result.json" ] && exit 0
  PLANNER_URL='"$URL"' timeout 1800 bash '"$ROOT"'/run_lento_allegro.sh allegro_grasp "$0" "$1" '"$OUT"' > /dev/null 2>&1
  ok=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"environment_success\"))" "$d/result.json" 2>/dev/null)
  n=$(ls "$d"/code_policy/cell_*.py 2>/dev/null | wc -l)
  echo "$(date +%H:%M:%S) task $0 seed $1 -> success=$ok cells=$n"
' | tee -a "$OUT/progress.log"
