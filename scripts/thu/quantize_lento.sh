#!/bin/bash
# Build a separate env with llm-compressor (serving env untouched) and quantize
# Lento to W4A16. Runs on CPU; takes ~30-60 min. Run inside tmux.
set -euo pipefail
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
unset UV_INDEX_URL UV_EXTRA_INDEX_URL INDEX_URL
export UV_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_DEFAULT_INDEX=https://pypi.org/simple
VENV=.venv-quant
uv venv --python 3.12 --allow-existing "$VENV"
uv pip install --python "$VENV/bin/python" \
  --index https://download.pytorch.org/whl/cu129 --index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match \
  "torch==2.13.0" "transformers==5.27.1" "llmcompressor==0.16.0" "compressed-tensors==0.21.0" accelerate
"$VENV/bin/python" -c "import llmcompressor, transformers, torch; print('llmcompressor', llmcompressor.__version__, 'transformers', transformers.__version__)"
export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=6,7   # GPUs 0-5 run the Lento stack
"$VENV/bin/python" quantize_lento_w4a16.py /share/aaronleonardglaser-local/Lento-1.0-W4A16
