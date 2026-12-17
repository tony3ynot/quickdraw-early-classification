#!/usr/bin/env bash
# ELECTS 학습(scripts/run_elects.sh)이 끝난 뒤의 분석. 저장된 obs_*.npz만 쓰므로 몇 분이면 끝난다.
#   1) ELECTS 모델: 고정 threshold와 정지 head를 baseline과 같은 정확도에서 비교 (stop_report)
#   2) baseline과 ELECTS 모델에 Deep Optimal Stopping 학습
#
#   bash scripts/post_elects.sh
set -uo pipefail

cd "$(dirname "$0")/.."
source ~/venvs/qd/bin/activate

python -m qd.stop_report --config configs/mamba_20cls_elects.yaml --reference mamba2_20cls
python -m qd.optimal_stopping --config configs/mamba_20cls.yaml
python -m qd.optimal_stopping --config configs/mamba_20cls_elects.yaml
