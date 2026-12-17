#!/usr/bin/env bash
# Train, then evaluate on test. If interrupted, the same command resumes training.
# Run inside tmux so it survives SSH disconnects.
#
#   tmux new -s train
#   bash scripts/run_baseline.sh configs/mamba_20cls.yaml
#   (detach with Ctrl+B then D; reattach with: tmux attach -t train)
set -euo pipefail

CONFIG=${1:-configs/mamba_20cls.yaml}
cd "$(dirname "$0")/.."
source ~/venvs/qd/bin/activate

python -m qd.train --config "$CONFIG" --resume
python -m qd.evaluate --config "$CONFIG"
