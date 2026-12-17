#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
VENV="${QD_VENV:-$HOME/venvs/qd-transformer}"
source "$VENV/bin/activate"
CONFIG="${1:-configs/agc_kd_20cls.yaml}"
OUTPUT="$(python -c 'import sys; from qd.common import load_config,run_dir; print(run_dir(load_config(sys.argv[1])))' "$CONFIG")"
mkdir -p "$OUTPUT"
exec > >(tee -a "$OUTPUT/pipeline.log") 2>&1
trap 'printf "Shell failure: line %s, exit %s\n" "$LINENO" "$?" > "$OUTPUT/SHELL_FAILED"' ERR
date -u +%FT%TZ
nvidia-smi
python -c 'import scipy' || python -m pip install 'scipy>=1.13,<2'
python -m pytest tests/test_transformer.py tests/test_kv_cache.py tests/test_agc_kd.py -q | tee "$OUTPUT/tests.log"
python -m qd.study --config "$CONFIG" --preflight-only
python -m qd.study --config "$CONFIG"
date -u +%FT%TZ
