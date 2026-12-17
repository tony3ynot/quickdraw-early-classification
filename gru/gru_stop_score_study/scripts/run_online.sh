#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
qd_python="${QD_PYTHON:-$HOME/venvs/qd/bin/python}"
exec "$qd_python" -u -m gru_stop.online "$@"
