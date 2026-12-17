"""End-to-end entry point: verify -> frozen predictions -> shared B0-B4 study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

from gru_stop.contracts import ROOT, load_config, load_backbone_config, path, smoke_config, verify_upstream
from gru_stop.export import plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("baseline","ranking","both"),default="baseline")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--plan",action="store_true")
    args=parser.parse_args()
    verify_upstream()
    if args.device == "cpu" and not args.smoke:
        parser.error("--device cpu is only supported with --smoke")
    names=("baseline","ranking") if args.model=="both" else (args.model,)
    configs=[]
    for name in names:
        cfg=load_config(ROOT/f"configs/stop_score_gru_{name}.yaml")
        if args.smoke:cfg=smoke_config(cfg)
        configs.append(cfg)
    if args.plan:
        print(json.dumps({"models":[plan(cfg) for cfg in configs],
                          "prediction_and_head_training_started":False,
                          "online_latency_measurement_in_default_run":False,
                          "heads_per_model":4*len(configs[0]["heads"]["seeds"]),
                          "upstream_shared_code_verified":True},ensure_ascii=False,indent=2))
        return
    if args.smoke:
        subprocess.run([sys.executable,"-m","tests.test_stop_features"],cwd=ROOT,check=True)
    # A single GPU benchmark at a time, also respecting the previous GRU package.
    import fcntl
    backbone=load_backbone_config(configs[0])
    lockfile=path(backbone["train"]["out_dir"])/".gru_experiments.lock"
    lockfile.parent.mkdir(parents=True,exist_ok=True)
    with lockfile.open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError("Another GRU experiment is running. Finish it before starting this study.") from exc
        for cfg in configs:
            out=path(cfg["out_dir"])/cfg["name"]
            out.mkdir(parents=True,exist_ok=True)
            resolved=out/"resolved_config.yaml"
            text=yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True)
            # Export/head fingerprints check configuration changes before reuse.
            if resolved.exists() and resolved.read_text(encoding="utf-8")!=text and (out/"study_identity.json").exists():
                raise ValueError("Completed study configuration changed; use a new output name")
            resolved.write_text(text,encoding="utf-8")
            for module in ("gru_stop.export","gru_stop.study"):
                command=[sys.executable,"-u","-m",module,"--config",str(resolved),"--device",args.device]
                if args.smoke and module=="gru_stop.study":command.append("--smoke")
                print("RUN:"," ".join(command),flush=True)
                subprocess.run(command,cwd=ROOT,check=True)
            print(f"COMPLETE: {out/'summary.md'}",flush=True)
    print("All requested GRU B0-B4 studies completed. Online timing is an optional separate command.",flush=True)


if __name__ == "__main__":
    main()
