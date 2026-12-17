#!/usr/bin/env bash
# Quick check that runs without a GPU in a few minutes. No training: it uses the saved weights and outputs.
#
#   bash scripts/demo.sh [path to gru_calibration_raw.tar.gz, default: inside outputs/]
#   PYTHON=.venv/bin/python bash scripts/demo.sh      # to use a different Python
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=${PYTHON:-python}
RAW=${1:-outputs/gru_calibration_raw.tar.gz}
step() { printf '\n========== %s ==========\n' "$1"; }

step "1. Stop-score features never use future observations"
$PY -m tests.test_stop_features

step "2. Transformer unit tests (causal mask, KV cache, KD loss, AGC)"
(cd transformer && $PY -m pytest tests -q)

step "3. Real test sketches: prediction at each checkpoint and Fixed 0.9 / AGC stops (CE, KD)"
(cd transformer && $PY demo_stop.py samples/bicycle.npy samples/umbrella.npy \
  && $PY demo_stop.py samples/bicycle.npy --checkpoint models/kd_best.pt)

step "4. Paper Tables 3, 4, 5(a) from the saved outputs"
if [ -f "$RAW" ]; then
  $PY analysis/analyze.py "$RAW" --results results --out analysis/out
  $PY - <<'PY'
import pandas as pd
s = pd.read_csv("analysis/out/summary.csv")
t = s.pivot_table(index="model", columns="condition", values="MO", sort=False).round(2)
print("\nTable 3 Mean Observation (%):\n" + t.to_string())
PY
else
  echo "Skipped: $RAW not found (GRU test prediction bundle)"
fi
