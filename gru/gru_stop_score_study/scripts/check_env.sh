#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
qd_python="${QD_PYTHON:-$HOME/venvs/qd/bin/python}"
"$qd_python" - <<'PY'
import importlib.util
required={"torch":"torch", "numpy":"numpy", "yaml":"PyYAML", "scipy":"scipy"}
missing=[package for module,package in required.items() if importlib.util.find_spec(module) is None]
if missing:
    raise SystemExit("Missing packages: "+", ".join(missing)+". Reuse the existing GRU environment; install only missing packages.")
import torch,scipy,numpy,yaml
print("PyTorch",torch.__version__,"SciPy",scipy.__version__)
print("CUDA:",torch.cuda.is_available())
if not torch.cuda.is_available():raise SystemExit("Use the GPU VM SSH terminal for the formal experiment.")
print("GPU:",torch.cuda.get_device_name())
PY
