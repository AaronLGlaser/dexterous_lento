#!/bin/bash
# DAgger collection: Lento-Dex drives on fresh seeds, the teacher labels every state.
# Usage: run_dagger_batch.sh [parallel_jobs]   (peg/cube weighted: they fail more)
JOBS=${1:-10}
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$ROOT/dagger_runs
mkdir -p "$OUT"
{ for s in $(seq 601 660); do echo "1 $s"; echo "2 $s"; done; for s in $(seq 601 630); do echo "0 $s"; done; } |
xargs -P "$JOBS" -L 1 bash -c '
  d='"$OUT"'/allegro_grasp_t${0}_s${1}
  [ -f "$d/result.json" ] && exit 0
  timeout 2400 bash '"$ROOT"'/run_dagger_allegro.sh allegro_grasp "$0" "$1" > /dev/null 2>&1
  ok=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(\"environment_success\"))" "$d/result.json" 2>/dev/null)
  n=$(wc -l < "$d/teacher.jsonl" 2>/dev/null); m=$(grep -c "\"driver\": \"model\"" "$d/teacher.jsonl" 2>/dev/null)
  echo "$(date +%H:%M:%S) task $0 seed $1 -> success=$ok decisions=$n model_driven=$m"
' | tee -a "$OUT/progress.log"
