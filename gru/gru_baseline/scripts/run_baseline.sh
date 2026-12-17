#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/gru_20cls.yaml}"
source "$HOME/venvs/qd/bin/activate"
# A single lock covers training AND evaluation, preventing duplicate jobs.
RUN_DIR="$(python -c 'import sys; from qd_gru.common import load_config, run_dir; print(run_dir(load_config(sys.argv[1])))' "$CONFIG")"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/.baseline.lock"
flock -n 9 || { echo "This experiment is already running: $RUN_DIR" >&2; exit 1; }
python -u -m qd_gru.train --config "$CONFIG" --resume
python -u -m qd_gru.evaluate --config "$CONFIG"
