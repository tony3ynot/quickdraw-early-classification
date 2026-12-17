"""Create a compact downloadable archive after a comparison has completed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile


def pack_results(results, output):
    root = Path(results).expanduser().resolve()
    archive = Path(output).expanduser().resolve()
    if root == archive or root in archive.parents:
        raise ValueError("Place the archive outside the results directory")
    report = root / "comparison.json"
    if not report.is_file():
        raise FileNotFoundError("comparison.json is missing; finish the comparison first")
    result = json.loads(report.read_text(encoding="utf-8"))
    temporary = archive.with_suffix(archive.suffix + ".tmp")
    archive.parent.mkdir(parents=True, exist_ok=True)

    def retained(member):
        parts = Path(member.name).parts
        if "prediction_cache" in parts or member.issym() or member.islnk():
            return None
        return member

    try:
        with tarfile.open(temporary, "w:gz") as tar:
            tar.add(root, arcname=root.name, filter=retained)
            for label, model in result.get("models", {}).items():
                checkpoint = Path(model["checkpoint"]).expanduser()
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
                tar.add(checkpoint, arcname=f"checkpoints/{label}/{checkpoint.name}")
                for name in ("train_summary.json", "history.json", "resolved_config.json", "train.log"):
                    extra = checkpoint.parent / name
                    if extra.is_file():
                        tar.add(extra, arcname=f"checkpoints/{label}/{name}")
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description="Archive reports, records and chosen checkpoints, excluding regenerable prediction caches")
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(pack_results(args.results, args.output))


if __name__ == "__main__":
    main()
