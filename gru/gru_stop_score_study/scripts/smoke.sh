#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
qd_python="${QD_PYTHON:-$HOME/venvs/qd/bin/python}"
"$qd_python" -m unittest discover -s tests -p 'test_*.py'
"$qd_python" -m tests.test_stop_features
exec "$qd_python" -u -m gru_stop.workflow --smoke "$@"
