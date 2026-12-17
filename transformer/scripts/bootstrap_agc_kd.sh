#!/usr/bin/env bash
# New Ubuntu GPU VM; preserve a working CUDA PyTorch environment if available.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${QD_VENV:-$HOME/venvs/qd-transformer}"
nvidia-smi
if [[ ! -x "$VENV/bin/python" ]]; then
  if ! python3 -m venv --system-site-packages "$VENV"; then
    sudo -n apt-get update
    sudo -n apt-get install -y python3-venv
    python3 -m venv --system-site-packages "$VENV"
  fi
fi
source "$VENV/bin/activate"
python -m pip install --upgrade pip
if ! python -c 'import torch; assert str(torch.__version__) == "2.8.0+cu128"; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'; then
  python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
fi
python -m pip install -r requirements-agc-kd.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA driver unavailable"; assert "L4" in torch.cuda.get_device_name(0), "L4 required for latency comparison"'
echo "Environment ready. Start detached: bash scripts/launch_agc_kd.sh"
