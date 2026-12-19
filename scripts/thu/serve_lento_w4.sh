#!/bin/bash
# Serve the 4-bit Lento (W4A16) on ONE 3090 as an extra planner replica for
# replay generation. Same vLLM env/settings as the main stack.
# Usage: serve_lento_w4.sh <gpu> <port>      (e.g. 6 26794, 7 26795)
set -o pipefail
GPU=${1:-6}; PORT=${2:-26794}
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
export HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH=/share/aaronleonardglaser-local/lento_dex/ruainfer/.venv-vllm-cu12/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export VLLM_USE_FLASHINFER_SAMPLER=0
# same engine as the RUAInfer-launched server (its old-runner profiling path fails on Qwen3-VL)
export VLLM_USE_V2_MODEL_RUNNER=1
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p serve_logs /dev/shm/ruainfer/media
ruainfer/.venv-vllm-cu12/bin/vllm serve /share/aaronleonardglaser-local/Lento-1.0-W4A16 \
  --served-model-name /share/aaronleonardglaser-local/Lento-1.0 \
  --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --gpu-memory-utilization 0.95 \
  --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 4160 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --attention-backend FLASH_ATTN \
  --mamba-cache-mode align --async-scheduling --allowed-local-media-path /dev/shm/ruainfer/media \
  \
  2>&1 | tee "serve_logs/lento_w4_gpu${GPU}.log"
