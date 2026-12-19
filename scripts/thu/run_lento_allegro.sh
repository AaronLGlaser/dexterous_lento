#!/bin/bash
# One Lento episode on the Allegro hand through RPent (--robot allegro).
# Usage: run_lento_allegro.sh <suite> <task> <seed> [out_root]
#   suites: allegro_grasp (task index cycles bottle/peg/cube) or allegro_<task>
# Env PLANNER_URL (optional): planner replica, e.g. http://127.0.0.1:26794/v1
set -o pipefail
SUITE=${1:-allegro_grasp}; TASK=${2:-0}; SEED=${3:-0}
OUT_ROOT=${4:-/share/aaronleonardglaser-local/lento_dex/allegro_runs}
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
. ./env_sim.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export LENTO_DEX_REPO=/share/aaronleonardglaser-local/lento_dex/repo
OUT="$OUT_ROOT/${SUITE}_t${TASK}_s${SEED}"
mkdir -p "$OUT" /dev/shm/ruainfer/media
EXTRA=()
if [ -n "${PLANNER_URL:-}" ]; then
  EXTRA=(--planner-url "$PLANNER_URL" --planner-model /share/aaronleonardglaser-local/Lento-1.0)
  echo "$PLANNER_URL" > "$OUT/planner_url.txt"
fi
cd rpent
.venv-libero/bin/rpent --robot allegro --suite "$SUITE" --task "$TASK" --seed "$SEED" \
  --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
  --ruainfer-url http://127.0.0.1:8080 "${EXTRA[@]}" --no-async-observer --pointing-mode molmo --map \
  --reset-protocol lento --reasoning-effort none --record-trajectory --output-dir "$OUT" 2>&1 | tee "$OUT/run_console.log"
