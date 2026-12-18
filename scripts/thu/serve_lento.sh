#!/bin/bash
# Start the Lento stack (planner/observer, Molmo, FastSAM+SigLIP2) on the 3090 server.
# Run inside tmux:  tmux new-session -d -s lento -n serve ./serve_lento.sh
set -o pipefail
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
export HF_HUB_OFFLINE=1
# vLLM imports torchcodec at startup; the only torchcodec matching torch 2.13 is a
# CUDA 13 build. Its CUDA 13 libs (nvrtc, cudart) are only loaded, never used
# (no video decoding), so this works on the CUDA 12.2 driver.
export LD_LIBRARY_PATH=/share/aaronleonardglaser-local/lento_dex/ruainfer/.venv-vllm-cu12/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# FlashInfer's sampler JIT-compiles with nvcc, which the server doesn't have;
# vLLM's built-in PyTorch sampler needs no compiler.
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p serve_logs
cd ruainfer
.venv-vllm-cu12/bin/ruainfer serve --config ../lento_3090_8gpu.yaml \
  --log-dir ../serve_logs --timeout 1800 2>&1 | tee ../serve.log
