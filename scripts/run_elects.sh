#!/usr/bin/env bash
# ELECTS 학습: baseline과 같은 조건(30 epoch, 처음부터)에 ELECTS loss만 추가 (a = 0.5).
# 끝나면 관찰 시점별 출력(obs_*.npz)을 저장해 정지 정책을 재학습 없이 분석할 수 있게 한다.
# 중간에 끊겨도 같은 명령으로 이어서 진행된다.
#
#   tmux new -s train
#   bash scripts/run_elects.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source ~/venvs/qd/bin/activate
CONFIG=configs/mamba_20cls_elects.yaml

python -m qd.train --config "$CONFIG" --resume
python -m qd.dump --config "$CONFIG"
