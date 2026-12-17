#!/usr/bin/env bash
# Run once on the VM: creates the ~/venvs/qd virtualenv and installs PyTorch and Mamba.
# Assumes Ubuntu 22.04 with an NVIDIA driver installed (nvidia-smi works). Does not use sudo.
#
#   bash scripts/setup_env.sh
set -euo pipefail

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

[ -d ~/venvs/qd ] || uv venv ~/venvs/qd --python 3.10
source ~/venvs/qd/bin/activate

uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy pyyaml einops transformers packaging
# mamba-ssm uses a prebuilt wheel matching the torch version (no g++ needed).
# --no-deps keeps dependency resolution from replacing torch with another version.
uv pip install --no-deps \
  "https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"

python -c "import torch, mamba_ssm; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
