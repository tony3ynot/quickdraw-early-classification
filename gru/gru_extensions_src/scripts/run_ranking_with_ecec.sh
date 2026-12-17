#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source "$HOME/venvs/qd/bin/activate"
python -u -m qd_exp.workflow --kind ranking --config configs/ranking.yaml --with-ecec "$@"
