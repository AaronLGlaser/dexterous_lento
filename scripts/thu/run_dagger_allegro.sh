#!/bin/bash
# One DAgger episode: Lento-Dex drives (via the env server proxy), the teacher labels every state.
# Lento's exact format. The env server also serves the teacher as an
# OpenAI-style planner; RPent uses it instead of Lento (no Lento GPUs needed;
# Molmo + fastseg still come from the RUAInfer gateway).
# Usage: run_teacher_allegro.sh <suite> <task> <seed> [out_root]
set -o pipefail
SUITE=${1:-allegro_grasp}; TASK=${2:-0}; SEED=${3:-0}
OUT_ROOT=${4:-/share/aaronleonardglaser-local/lento_dex/dagger_runs}
DAGGER_URL=${DAGGER_URL:-http://127.0.0.1:26793/v1}
DAGGER_MODEL=${DAGGER_MODEL:-/share/aaronleonardglaser-local/Lento-Dex-v1}
ROOT=/share/aaronleonardglaser-local/lento_dex
cd $ROOT
. ./env.sh
. ./env_sim.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export LENTO_DEX_REPO=$ROOT/repo
PY=$ROOT/rpent/.venv-libero/bin/python
OUT="$OUT_ROOT/${SUITE}_t${TASK}_s${SEED}"
rm -rf "$OUT"; mkdir -p "$OUT" /dev/shm/ruainfer/media
read EPORT TPORT < <($PY -c "import socket
s=[socket.socket() for _ in range(2)]
[x.bind(('127.0.0.1',0)) for x in s]; print(*[x.getsockname()[1] for x in s])")
PROTO=$(cd rpent && $PY -c "from components.sim.libero.reset_seed import resolve_reset_protocol_id as r; print(r('xr3'))  # --reset-protocol lento == xr3 on the wire")
$PY $ROOT/repo/lento_dex/rpent_env/env_server.py --suite "$SUITE" --task "$TASK" --seed "$SEED" \
  --host 127.0.0.1 --port "$EPORT" --teacher-port "$TPORT" --reset-protocol-id "$PROTO" \
  --teacher-log "$OUT/teacher.jsonl" --perturb none --dagger-url "$DAGGER_URL" --dagger-model "$DAGGER_MODEL" > "$OUT/env_server.log" 2>&1 &
EPID=$!
trap 'kill $EPID 2>/dev/null' EXIT
for i in $(seq 1 60); do curl -s -m 2 -o /dev/null "http://127.0.0.1:$TPORT/v1/models" && break; sleep 1; done
cd rpent
.venv-libero/bin/rpent --robot allegro --suite "$SUITE" --task "$TASK" --seed "$SEED" \
  --env-endpoint "http://127.0.0.1:$EPORT" \
  --planner stateless --stateless-backend api --policy-mode code --code-api lento --no-am \
  --ruainfer-url http://127.0.0.1:8080 --planner-url "http://127.0.0.1:$TPORT/v1" \
  --planner-model /share/aaronleonardglaser-local/Lento-1.0 \
  --no-async-observer --pointing-mode molmo --map \
  --reset-protocol lento --reasoning-effort none --record-trajectory --output-dir "$OUT" > "$OUT/run_console.log" 2>&1
