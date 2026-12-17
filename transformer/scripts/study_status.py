"""Read-only terminal status, no torch import and no background monitor."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=Path.home()/"runs/transformer4_agc_kd_v1")
args = parser.parse_args()
root = args.run_dir
print(f"RUN: {root}")
for name in ("process.json", "progress.json", "FAILED.json", "COMPLETED.json"):
    path = root / name
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{name}:\n{json.dumps(value, indent=2, ensure_ascii=False)}")
        if name == "process.json":
            try:
                os.kill(value["pid"], 0)
                print("PROCESS: alive (PID existence check)")
            except (OSError, ProcessLookupError):
                print("PROCESS: not running")
        if name == "progress.json":
            age = (datetime.now(timezone.utc)-datetime.fromisoformat(value["updated_utc"])).total_seconds()
            print(f"Last progress update: {age:.0f} seconds ago")
for arm in ("baseline", "kd"):
    checkpoints = sorted((root/arm/"checkpoints").glob("epoch_*.pt"))
    print(f"{arm}: {len(checkpoints)} epoch snapshots; latest={checkpoints[-1].name if checkpoints else '-'}")
shell_failure = root / "SHELL_FAILED"
if shell_failure.exists():
    print(shell_failure.read_text())
