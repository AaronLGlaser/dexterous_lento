#!/bin/bash
# RUAInfer serving env for thu: same packages as ruainfer/scripts/env_setup/setup_a800.sh,
# but CUDA 12.9 builds of vLLM + PyTorch, because the server's driver (535) only
# supports CUDA <= 12.2 and the default CUDA 13 wheels refuse to start.
# CUDA 12.x builds run on any 12.x driver (minor-version compatibility).
set -euo pipefail
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
WHEEL=/share/aaronleonardglaser-local/lento_dex/wheels/vllm-0.28.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
VENV=ruainfer/.venv-vllm-cu12
uv venv --python 3.12 --allow-existing "$VENV"
uv pip install --python "$VENV/bin/python" \
  --default-index "$UV_INDEX_URL" \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match \
  "$WHEEL" \
  "transformers>=4.51.0" "xxhash>=3.5.0" "msgspec>=0.20.0" "urllib3>=2.0.0" \
  "Pillow>=10.0.0" "msgpack>=1.0" "ultralytics>=8.4.0" "ultralytics-thop>=2.0.0" \
  "scipy>=1.14.0" "imageio>=2.35.0" "pyyaml>=6.0" "pydantic>=2.0" "httpx>=0.27" "pytest>=8.0"
uv pip install --python "$VENV/bin/python" -e ruainfer --no-deps
"$VENV/bin/python" -c "import torch, vllm, ruainfer; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available()); x=torch.ones(4, device='cuda'); print('gpu op ok', float((x*2).sum()))"
echo INSTALL_OK
