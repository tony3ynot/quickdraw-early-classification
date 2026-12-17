#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/venvs/qd/bin/activate"
python -m unittest discover -s tests -v
# Each smoke attempt is isolated, so a failed attempt can be retried safely.
SMOKE_NAME="gru_smoke_$(date -u +%Y%m%dT%H%M%S)_$$"
python -u -m qd_gru.train --config configs/gru_20cls.yaml --run-name "$SMOKE_NAME" --max-steps 20
SMOKE_DIR="$(python -c 'import sys; from pathlib import Path; from qd_gru.common import load_config; print(Path(load_config(sys.argv[1])["train"]["out_dir"]) / sys.argv[2])' configs/gru_20cls.yaml "$SMOKE_NAME")"
python -u -m qd_gru.evaluate --config configs/gru_20cls.yaml --run-name "$SMOKE_NAME" --checkpoint "$SMOKE_DIR/smoke_last.pt" --limit 32 --modes recompute stream_chunk stream_token
