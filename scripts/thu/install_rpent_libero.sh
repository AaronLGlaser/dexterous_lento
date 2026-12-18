#!/bin/bash
# Install RPent + its LIBERO robot on thu without GitHub access: every
# https://github.com/<org>/<repo> URL is redirected to the bare mirrors copied
# to lento_dex/git-mirrors (env-only; ~/.gitconfig untouched).
# Python packages: Tsinghua mirror first (fast), pypi.org only for packages the
# mirror lacks (e.g. openai-codex). In uv, UV_INDEX entries take priority over
# the default index, so the mirror goes in UV_INDEX and pypi.org is the default.
set -euo pipefail
cd /share/aaronleonardglaser-local/lento_dex
. ./env.sh
export GIT_CONFIG_COUNT=2
export GIT_CONFIG_KEY_0="url.file:///share/aaronleonardglaser-local/lento_dex/git-mirrors/github.com/.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/"
export GIT_CONFIG_KEY_1="protocol.file.allow"
export GIT_CONFIG_VALUE_1="always"
unset UV_INDEX_URL UV_EXTRA_INDEX_URL INDEX_URL
export UV_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_DEFAULT_INDEX=https://pypi.org/simple
# big pypi-only wheels downloaded on the laptop and copied over (e.g. openai-codex-cli-bin)
export UV_FIND_LINKS=/share/aaronleonardglaser-local/lento_dex/wheels
cd rpent
./rpent-install.sh install robot-libero --venv .venv-libero
.venv-libero/bin/python -c "import libero, robosuite, mujoco, rpent; print('libero ok, mujoco', mujoco.__version__)"
echo INSTALL_OK
