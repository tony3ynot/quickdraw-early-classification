#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
qd_python="${QD_PYTHON:-$HOME/venvs/qd/bin/python}"
if [[ ! -x "$qd_python" ]]; then
  echo "Existing GRU Python not found: $qd_python. Set QD_PYTHON to the working environment." >&2
  exit 1
fi
exec "$qd_python" -u -m gru_stop.workflow "$@"
