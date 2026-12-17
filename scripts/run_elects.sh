#!/usr/bin/env bash
# ELECTS training: same setup as the baseline (30 epochs from scratch) plus the ELECTS loss (a = 0.5).
# Afterwards it saves per-checkpoint outputs (obs_*.npz) so stopping policies can be analysed without retraining.
# If interrupted, the same command resumes.
#
#   tmux new -s train
#   bash scripts/run_elects.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source ~/venvs/qd/bin/activate
CONFIG=configs/mamba_20cls_elects.yaml

python -m qd.train --config "$CONFIG" --resume
python -m qd.dump --config "$CONFIG"
