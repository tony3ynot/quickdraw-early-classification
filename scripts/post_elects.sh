#!/usr/bin/env bash
# Analysis after ELECTS training (scripts/run_elects.sh). Uses only the saved obs_*.npz, so it takes minutes.
#   1) ELECTS model: fixed threshold vs. stop head at the baseline's accuracy (stop_report)
#   2) Deep Optimal Stopping on the baseline and ELECTS models
#
#   bash scripts/post_elects.sh
set -uo pipefail

cd "$(dirname "$0")/.."
source ~/venvs/qd/bin/activate

python -m qd.stop_report --config configs/mamba_20cls_elects.yaml --reference mamba2_20cls
python -m qd.optimal_stopping --config configs/mamba_20cls.yaml
python -m qd.optimal_stopping --config configs/mamba_20cls_elects.yaml
