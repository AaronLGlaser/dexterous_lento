#!/bin/bash
# One Lento episode on LIBERO through RPent, served by the local RUAInfer stack.
# Usage: run_lento_libero.sh <suite> <task> <seed> [out_root]
# Records the exact model inputs/outputs (--record-trajectory) for replay SFT data.
set -o pipefail
SUITE=${1:-libero_goal}; TASK=${2:-0}; SEED=${3:-0}
OUT_ROOT=${4:-/share/aaronleonardglaser-local/lento_dex/replay_runs}
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
. ./env_sim.sh
# 8 episodes run in parallel on a shared 128-core box: cap per-process threads
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
OUT="$OUT_ROOT/${SUITE}_t${TASK}_s${SEED}"
mkdir -p "$OUT"
cd rpent
.venv-libero/bin/rpent --robot libero --libero-type standard --suite "$SUITE" --task "$TASK" --seed "$SEED" \
  --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
  --ruainfer-url http://127.0.0.1:8080 --no-async-observer --pointing-mode molmo --map \
  --reset-protocol lento --reasoning-effort none --record-trajectory --output-dir "$OUT" 2>&1 | tee "$OUT/run_console.log"
