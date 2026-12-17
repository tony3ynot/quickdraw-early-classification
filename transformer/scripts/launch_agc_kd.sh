#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUTPUT="$HOME/runs/transformer4_agc_kd_v1"
mkdir -p "$OUTPUT"
if [[ -f "$OUTPUT/launcher.pid" ]]; then
  OLD_PID="$(cat "$OUTPUT/launcher.pid")"
  OLD_COMMAND="$(ps -p "$OLD_PID" -o args= 2>/dev/null || true)"
  if [[ "$OLD_COMMAND" == *scripts/run_agc_kd.sh* ]]; then
    echo "Launcher already running: PID $OLD_PID"
    exit 1
  fi
fi
rm -f "$OUTPUT/SHELL_FAILED"
nohup bash scripts/run_agc_kd.sh > "$OUTPUT/launcher.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$OUTPUT/launcher.pid"
echo "Started study launcher PID=$PID"
echo "Status: python3 scripts/study_status.py"
echo "Logs: tail -n 50 -f $OUTPUT/pipeline.log"
