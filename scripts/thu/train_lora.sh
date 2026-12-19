#!/bin/bash
# LoRA training on all 8 GPUs. Usage: train_lora.sh OUT_DIR DATA.jsonl [DATA2.jsonl ...] -- [extra args]
ROOT=/share/aaronleonardglaser-local/lento_dex
OUT=$1; shift
DATA=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do DATA+=(--data "$1"); shift; done; [ "$1" = "--" ] && shift
mkdir -p "$OUT"
cd "$ROOT/repo"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_P2P_DISABLE=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
"$ROOT/.venv-quant/bin/torchrun" --nproc-per-node 8 --master-port 29531 -m lento_dex.train.train_lora \
  "${DATA[@]}" --out "$OUT" "$@" 2>&1 | grep --line-buffered -v -i "pynvml\|FutureWarning" | tee -a "$OUT/train.log"
