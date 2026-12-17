"""Reproducible GRU baseline / ECEC / ranking-loss comparison workflows.

Policy choices use validation only and are saved before the first test read.
Cached predictions provide diagnostics; latency is always measured by actually
running each frozen policy online with batch size one.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

from qd_exp.cache import file_sha256, load_checkpoint_model, prepare_predictions, save_json_atomic
from qd_exp.metrics import summarize_policy, summarize_predictions
from qd_exp.protocol import (offline_records, select_policies, tradeoff_curve,
                             validation_tradeoff_thresholds)


def load_experiment_config(path):
    with Path(path).expanduser().open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    for section, keys in (("data", ("raw_dir", "cache_dir")),
                          ("train", ("out_dir",)),
                          ("experiment", ("output_dir", "baseline_checkpoint"))):
        for key in keys:
            cfg[section][key] = str(Path(cfg[section][key]).expanduser())
    return cfg


def lambda_tag(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("Ranking lambda must be finite and nonnegative")
    return format(value, "g").replace(".", "p")


def train_and_select(cfg, output, args):
    """Train candidates from the same seed; select by validation, never test."""
    if args.sweep and args.smoke:
        raise ValueError("--sweep and --smoke cannot be combined")
    values = (args.lambdas or cfg["experiment"].get("ranking_lambdas", [1., 3., 6.])) if args.sweep else [cfg["train"]["ranking_lambda"]]
    values = list(dict.fromkeys(float(value) for value in values))
    trials = []
    generated = output / "training_configs"
    generated.mkdir(parents=True, exist_ok=True)
    for value in values:
        trial = copy.deepcopy(cfg)
        trial["train"]["ranking_lambda"] = value
        trial["run_name"] = f"gru2_20cls_rank_lam{lambda_tag(value)}"
        if args.smoke:
            trial["run_name"] += f"_smoke_{time.time_ns()}"
        path = generated / f"{trial['run_name']}.yaml"
        path.write_text(yaml.safe_dump(trial, sort_keys=False, allow_unicode=True), encoding="utf-8")
        command = [sys.executable, "-u", "-m", "qd_exp.train_ranking", "--config", str(path), "--device", args.device]
        if args.smoke:
            command.extend(["--max-steps", str(args.smoke_steps), "--run-name", trial["run_name"] + "_trial"])
            # Smoke trainer requires an override distinct from config.run_name.
            trial["run_name"] += "_trial"
        else:
            command.append("--resume")
        print("Training:", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        run = Path(trial["train"]["out_dir"]) / trial["run_name"]
        summary = json.loads((run / "train_summary.json").read_text(encoding="utf-8"))
        if not args.smoke and not summary.get("completed", False):
            raise RuntimeError(f"Training incomplete: {run}")
        checkpoint = run / ("smoke_last.pt" if args.smoke else "best.pt")
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        trials.append({"lambda": value, "run_name": trial["run_name"], "checkpoint": str(checkpoint),
                       "best_val_mean_acc": summary.get("best_val_mean_acc"),
                       "best_epoch": summary["best_epoch"], "train_seconds": summary["train_seconds"],
                       "completed": summary["completed"]})
    selected = trials[0] if args.smoke else sorted(trials, key=lambda item: (-item["best_val_mean_acc"], item["lambda"]))[0]
    result = {"selection": "maximum mean validation accuracy over 10 fractions; smaller lambda breaks ties",
              "test_used_for_selection": False, "sweep": bool(args.sweep), "trials": trials,
              "selected": selected,
              "default_lambda_note": "6 follows the original paper's setting, not a QuickDraw-tuned optimum"}
    save_json_atomic(output / "ranking_selection.json", result)
    return Path(selected["checkpoint"]), result


def _subset_on_device(split, indices, device):
    import torch
    from qd_gru.data import SketchSplit
    idx = torch.as_tensor(indices, dtype=torch.long, device=split.points.device)
    return SketchSplit(split.points[idx], split.lengths[idx], split.labels[idx], split.scale).to(device)


def _public_policy(spec):
    return {key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in spec.items()}


def run_comparison(cfg, output, args, ranking_checkpoint=None, ranking_selection=None):
    import torch
    from qd_exp.online import evaluate_online
    from qd_exp.report import write_report
    from qd_gru.common import count_parameters
    from qd_gru.data import load_split

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run in the GPU VM SSH terminal.")
    torch.set_num_threads(int(cfg["eval"].get("cpu_threads", 2)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ec, exp = cfg["eval"], cfg["experiment"]
    fractions = ec["fractions"]
    checkpoints = {"baseline": Path(exp["baseline_checkpoint"])}
    if ranking_checkpoint is not None:
        checkpoints["ranking"] = ranking_checkpoint
    ecec_enabled = args.kind == "ecec" or args.with_ecec
    models, frozen = {}, {}
    selection = {"ranking": ranking_selection} if ranking_selection else {}
    valid_limit = args.valid_limit if args.valid_limit is not None else (1000 if args.smoke else None)
    test_limit = args.limit if args.limit is not None else (64 if args.smoke else None)
    prediction_dir = output / "prediction_cache"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    # No test split is loaded anywhere in this stage.
    for label, path in checkpoints.items():
        model, checkpoint, data_cache, meta = load_checkpoint_model(path, cfg, args.device,
                                                                   allow_smoke=args.smoke)
        valid_split = load_split(data_cache, "valid")
        valid_file = prediction_dir / f"{label}_valid_limit{valid_limit or 'all'}.npz"
        valid = prepare_predictions(model, valid_split, fractions, path, valid_file, meta["classes"],
                                    batch_size=int(exp.get("validation_prediction_batch_size", 512)),
                                    device=args.device, limit=valid_limit, seed=int(cfg["seed"]),
                                    smoke=args.smoke, data_id=str(data_cache) + ":valid")
        if ecec_enabled:
            specs, chosen, parts = select_policies(valid, fractions,
                alpha=float(exp.get("alpha", .8)), smoothing=float(exp.get("smoothing", 0.)), seed=int(cfg["seed"]))
            selection[label] = chosen
            np.savez_compressed(output / f"{label}_validation_partition.npz",
                                **{key: valid["indices"][idx] for key, idx in parts.items()})
        else:
            specs = [{"type": "fixed", "threshold": .9, "key": "fixed_090", "label": "Fixed 0.90"}]
            selection[label] = {"policy": "prespecified max-softmax 0.90"}
        traces = {spec["key"]: validation_tradeoff_thresholds(valid, spec) for spec in specs}
        frozen[label] = {"policies": specs, "tradeoff_thresholds": traces}
        save_json_atomic(output / f"{label}_frozen_policies.json", {
            "checkpoint_sha256": file_sha256(path), "classes": meta["classes"], "fractions": fractions,
            "policies": [_public_policy(spec) for spec in specs], "selection": selection[label],
            "tradeoff_thresholds": traces, "test_used_for_policy_selection": False})
        models[label] = {"model": model, "checkpoint": checkpoint, "path": path,
                         "data_cache": data_cache, "meta": meta}
        del valid_split, valid
    save_json_atomic(output / "selection_complete_before_test.json", {"selection": selection,
                       "all_policies_frozen": True, "test_read_started": False})
    result = {
        "protocol": {"kind": args.kind, "smoke": bool(args.smoke), "device": args.device,
                     "fractions": fractions, "test_limit": test_limit, "validation_limit": valid_limit,
                     "seed": int(cfg["seed"]), "batch_size": 1, "precision": "FP32", "tf32": False,
                     "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU diagnostic",
                     "validation_partition": "class-stratified 40% fit / 40% tune / 20% audit",
                     "checkpoint_selection_reused_validation": True,
                     "alpha": float(exp.get("alpha", .8)),
                     "ecec_included": ecec_enabled,
                     "formal_risk_guarantee": False,
                     "latency": "measured online, including model, CPU readout, fusion and stopping decision",
                     "flops": "1 MAC=1 FLOP; model matrix MACs and controller arithmetic separately recorded",
                     "test_used_for_selection": False,
                     "tradeoff": "descriptive test curves at thresholds frozen from validation; not used to select results",
                     "software": {"torch": str(torch.__version__), "cuda_runtime": torch.version.cuda},
                     "modes": ec.get("modes", ["recompute", "stream_chunk"])},
        "models": {}, "selection": selection, "conditions": []}
    reference = Path(__file__).resolve().parents[1] / "references" / "baseline_reference.json"
    if reference.exists():
        result["reference_baseline"] = json.loads(reference.read_text(encoding="utf-8"))
    expected_test_indices = None
    for label, loaded in models.items():
        model, path = loaded["model"], loaded["path"]
        checkpoint, meta = loaded["checkpoint"], loaded["meta"]
        test_split = load_split(loaded["data_cache"], "test")
        test_file = prediction_dir / f"{label}_test_limit{test_limit or 'all'}_batch1.npz"
        data = prepare_predictions(model, test_split, fractions, path, test_file, meta["classes"],
                                   batch_size=1, device=args.device, limit=test_limit,
                                   seed=int(cfg["seed"]), smoke=args.smoke,
                                   data_id=str(loaded["data_cache"]) + ":test")
        if expected_test_indices is None:
            expected_test_indices = data["indices"]
        elif not np.array_equal(expected_test_indices, data["indices"]):
            raise ValueError("Model comparisons must use identical test sketch indices")
        actual_split = _subset_on_device(test_split, data["indices"], args.device)
        curves = summarize_predictions(data["probabilities"], data["labels"], fractions,
                                       data["lengths"], data["prefix_lengths"])
        full_predictions = data["probabilities"][:, -1].argmax(-1)
        result["models"][label] = {"checkpoint": str(path), "checkpoint_sha256": file_sha256(path),
            "epoch": int(checkpoint["epoch"]), "n_params": count_parameters(model),
            "classes": meta["classes"], "normalization_scale": meta["scale"],
            "curves": curves, "n_test": len(data["labels"]), "full_split": len(data["labels"]) == len(test_split)}
        for spec in frozen[label]["policies"]:
            print(f"Comparing {label} / {spec['label']}", flush=True)
            offline = offline_records(data, spec)
            condition = {"id": f"{label}_{spec['key']}", "name": f"{label.title()} + {spec['label']}",
                         "model_label": label, "policy": {k: v for k, v in spec.items() if k != "table"},
                         "curves": curves, "offline": summarize_policy(offline, data["labels"], data["lengths"],
                             fractions, full_predictions, cfg["model"], len(meta["classes"])),
                         "online": {}, "offline_online_agreement": {},
                         "tradeoff": tradeoff_curve(data, spec, frozen[label]["tradeoff_thresholds"][spec["key"]], fractions)}
            packed = {"labels": data["labels"], "lengths": data["lengths"], "split_indices": data["indices"]}
            records_per_mode = {}
            for mode in ec.get("modes", ["recompute", "stream_chunk"]):
                records = evaluate_online(model, actual_split, fractions, spec, mode,
                                           warmup_iters=3 if args.smoke else int(ec.get("warmup_iters", 100)))
                condition["online"][mode] = summarize_policy(records, data["labels"], data["lengths"],
                    fractions, full_predictions, cfg["model"], len(meta["classes"]))
                condition["offline_online_agreement"][mode] = float(((records["stop_index"] == offline["stop_index"]) &
                                                                     (records["pred"] == offline["pred"])).mean())
                records_per_mode[mode] = records
                packed.update({f"{mode}_{key}": value for key, value in records.items()})
            modes = list(records_per_mode)
            condition["mode_decision_agreement"] = {
                f"{a} vs {b}": float(((records_per_mode[a]["stop_index"] == records_per_mode[b]["stop_index"]) &
                                     (records_per_mode[a]["pred"] == records_per_mode[b]["pred"])).mean())
                for i, a in enumerate(modes) for b in modes[i+1:]}
            np.savez_compressed(output / f"{condition['id']}_records.npz", **packed)
            result["conditions"].append(condition)
            save_json_atomic(output / "comparison_partial.json", result)
        del test_split, actual_split, data
    write_report(output, result)
    print(f"COMPLETE: {output / 'comparison.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Compare ECEC / Ranking Loss against the existing GRU baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--kind", choices=["ecec", "ranking"], required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Isolated small diagnostic, not a final result")
    parser.add_argument("--smoke-steps", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--valid-limit", type=int)
    parser.add_argument("--with-ecec", action="store_true", help="Ranking: also evaluate ECEC on both backbones")
    parser.add_argument("--sweep", action="store_true", help="Train all configured lambda candidates before any test")
    parser.add_argument("--lambdas", nargs="+", type=float)
    parser.add_argument("--plan", action="store_true", help="Show paths/budget without training or using PyTorch")
    args = parser.parse_args()
    cfg = load_experiment_config(args.config)
    if args.kind == "ecec" and (args.sweep or args.lambdas):
        parser.error("lambda settings apply to Ranking Loss only")
    if args.lambdas and not args.sweep:
        parser.error("--lambdas requires --sweep")
    if args.smoke_steps < 1 or any(x is not None and x < 1 for x in (args.limit, args.valid_limit)):
        parser.error("Step/sample limits must be positive")
    output = Path(cfg["experiment"]["output_dir"])
    if args.smoke:
        output = output.with_name(output.name + f"_smoke_{time.time_ns()}")
    elif args.limit is not None or args.valid_limit is not None or args.device == "cpu":
        output = output.with_name(output.name + "_diagnostic")
    elif args.with_ecec and args.kind == "ranking":
        output = output.with_name(output.name + "_with_ecec")
    if args.sweep and not args.smoke:
        output = output.with_name(output.name + "_sweep")
    if args.plan:
        print(json.dumps({"kind": args.kind, "baseline_checkpoint": cfg["experiment"]["baseline_checkpoint"],
                          "output_dir": str(output), "epochs_per_ranking_trial": cfg["train"]["epochs"],
                          "ranking_lambdas": (args.lambdas or cfg["experiment"].get("ranking_lambdas")) if args.sweep
                                else [cfg["train"].get("ranking_lambda", 6)],
                          "ecec_retrains_backbone": False, "test_batch_size": 1,
                          "smoke": args.smoke, "with_ecec": args.with_ecec}, indent=2))
        return
    if not Path(cfg["experiment"]["baseline_checkpoint"]).is_file():
        raise FileNotFoundError(f"Existing GRU baseline checkpoint missing: {cfg['experiment']['baseline_checkpoint']}")
    import fcntl
    lock_path = Path(cfg["train"]["out_dir"]) / ".gru_experiments.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another GRU experiment is running. Finish it before benchmarking this one.") from exc
        output.mkdir(parents=True, exist_ok=True)
        save_json_atomic(output / "experiment_config.json", cfg)
        ranking_checkpoint = None
        ranking_selection = None
        if args.kind == "ranking":
            ranking_checkpoint, ranking_selection = train_and_select(cfg, output, args)
        run_comparison(cfg, output, args, ranking_checkpoint, ranking_selection)


if __name__ == "__main__":
    main()
