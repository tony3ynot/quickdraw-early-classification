#!/usr/bin/env bash
# 빠른 실행 확인 (GPU 불필요, 수 분). 학습은 하지 않고 저장된 가중치와 출력만 쓴다.
#
#   bash scripts/demo.sh [gru_calibration_raw.tar.gz 경로, 기본값 outputs/ 안]
#   PYTHON=.venv/bin/python bash scripts/demo.sh      # 다른 파이썬을 쓸 때
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=${PYTHON:-python}
RAW=${1:-outputs/gru_calibration_raw.tar.gz}
step() { printf '\n========== %s ==========\n' "$1"; }

step "1. 정지 점수 입력 특징이 미래 시점을 쓰지 않는지 검사"
$PY -m tests.test_stop_features

step "2. Transformer 단위 테스트 (causal mask, KV cache, KD loss, AGC)"
(cd transformer && $PY -m pytest tests -q)

step "3. 실제 test 스케치: 시점별 예측과 Fixed 0.9 / AGC 정지 시점 (CE, KD)"
(cd transformer && $PY demo_stop.py samples/bicycle.npy samples/umbrella.npy \
  && $PY demo_stop.py samples/bicycle.npy --checkpoint models/kd_best.pt)

step "4. 저장된 출력으로 논문 Table 3, 4, 5(a) 계산"
if [ -f "$RAW" ]; then
  $PY analysis/analyze.py "$RAW" --results results --out analysis/out
  $PY - <<'PY'
import pandas as pd
s = pd.read_csv("analysis/out/summary.csv")
t = s.pivot_table(index="model", columns="condition", values="MO", sort=False).round(2)
print("\nTable 3 Mean Observation (%):\n" + t.to_string())
PY
else
  echo "$RAW 가 없어 건너뜀 (GRU test 예측 묶음)"
fi
