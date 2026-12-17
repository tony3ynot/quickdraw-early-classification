"""Detached AGC/KD study: preflight, matched training, calibration, test, report."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import torch

from qd.common import count_parameters, load_config, run_dir, set_seed
from qd.data import build_cache, load_meta, load_split
from qd.evaluate_cache import verify_prefixes
from qd.model import build_model
from qd.study_common import (atomic_json, configure_torch, digest_json, progress,
                             read_json, sha256, subset, utc_now, validation_partitions)
from qd.study_evaluate import calibrate_arm, collect_traces, evaluate_arm
from qd.study_report import build_report
from qd.study_train import dense_kd_loss, teacher_cache, train_arm


def source_files():
    base = Path(__file__).resolve().parent.parent
    files = []
    for directory in ("qd", "tests", "scripts", "configs"):
        files.extend(path for path in (base / directory).rglob("*")
                     if path.is_file() and path.suffix in (".py", ".yaml", ".sh", ".ps1"))
    files += [base / "requirements-agc-kd.txt", base / "AGC_KD_PROTOCOL.md", base / "AGC_REFERENCE.json"]
    return base, sorted(path for path in files if path.exists() and path.name != "recover_gpu_once.sh")


def freeze_protocol(root, cfg, cache, meta):
    base, files = source_files()
    sources = {str(path.relative_to(base)).replace("\\", "/"): sha256(path) for path in files}
    dataset_manifest_path = root / "dataset_manifest.json"
    dataset_manifest = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                        for path in sorted(cache.glob("*.npy"))}
    if dataset_manifest_path.exists() and read_json(dataset_manifest_path) != dataset_manifest:
        raise RuntimeError("Cached dataset changed after study creation")
    atomic_json(dataset_manifest_path, dataset_manifest)
    protocol = {"config": cfg, "sources": sources, "data_meta_sha256": sha256(cache / "meta.json"),
                "dataset_manifest_sha256": digest_json(dataset_manifest)}
    fingerprint = digest_json(protocol)
    path = root / "protocol.json"
    if path.exists():
        if read_json(path)["fingerprint"] != fingerprint:
            raise RuntimeError("Protocol/source changed after study creation. Use a new run_name; no mixed-source resume.")
    else:
        atomic_json(path, {**protocol, "fingerprint": fingerprint, "created_utc": utc_now(), "data_meta": meta})
        with zipfile.ZipFile(root / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for source in files:
                archive.write(source, str(source.relative_to(base)))
    return fingerprint


def prepare_partitions(root, cfg, meta, cache):
    sc = cfg["study"]
    for split in ("train", "valid", "test"):
        actual = sum(meta["counts"][name][split] for name in meta["classes"])
        if actual != sc[f"expected_{split}"]:
            raise ValueError(f"Unexpected {split} count: {actual}")
        points = np.load(cache/f"{split}_points.npy", mmap_mode="r")
        lengths = np.load(cache/f"{split}_lengths.npy", mmap_mode="r")
        labels = np.load(cache/f"{split}_labels.npy", mmap_mode="r")
        if points.shape != (actual, meta["pad_len"][split], 3) or lengths.shape != (actual,) or labels.shape != (actual,):
            raise ValueError(f"Cached array shape mismatch: {split}")
        if lengths.min() < 1 or lengths.max() > points.shape[1]:
            raise ValueError(f"Invalid cached lengths: {split}")
        observed_counts = np.bincount(labels.astype(np.int64), minlength=len(meta["classes"]))
        expected_counts = [meta["counts"][name][split] for name in meta["classes"]]
        if not np.array_equal(observed_counts, expected_counts):
            raise ValueError(f"Cached class count/order mismatch: {split}")
    if meta["classes"] != cfg["data"]["classes"] or any(meta["truncated"].values()):
        raise ValueError("Class order changed or sketches were truncated")
    if not np.isfinite(meta["scale"]) or meta["scale"] <= 0:
        raise ValueError("Invalid normalization scale")
    parts = validation_partitions(sc["expected_valid"], sc["model_selection_size"],
                                  sc["screening_size"], sc["calibration_size"], sc["partition_seed"])
    path = root / "validation_partitions.npz"
    if path.exists():
        with np.load(path) as stored:
            for key, value in parts.items():
                if not np.array_equal(value, stored[key]):
                    raise RuntimeError("Validation partition changed")
    else:
        np.savez_compressed(path, **parts)
    valid_labels = np.load(cache / "valid_labels.npy")
    atomic_json(root / "partition_summary.json", {"seed": sc["partition_seed"], "sha256": sha256(path),
                "partitions": {name: {"n": len(index), "class_counts": np.bincount(
                    valid_labels[index].astype(np.int64), minlength=len(meta["classes"])).tolist()}
                    for name, index in parts.items()}, "stratified": False})
    return parts


def preflight(cfg, train, valid, root):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    gpu = torch.cuda.get_device_name(0)
    if "L4" not in gpu:
        raise RuntimeError(f"Expected L4 for comparable latency, got {gpu}")
    set_seed(cfg["seed"])
    model = build_model(cfg["model"], len(cfg["data"]["classes"])).cuda()
    if count_parameters(model) != 796436:
        raise AssertionError("Backbone parameter count changed")
    sample = subset(train, np.arange(16))
    points, lengths, labels = sample.batch(torch.arange(16, device="cuda"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    losses = []
    teacher = build_model(cfg["model"], len(cfg["data"]["classes"])).cuda().eval().requires_grad_(False)
    with torch.no_grad():
        full = teacher(points)[torch.arange(16, device="cuda"), lengths-1]
    for _ in range(4):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(points)
        loss, ce, kd = dense_kd_loss(output, lengths, labels, full,
                                    cfg["study"]["kd_weight"], cfg["study"]["kd_temperature"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({"total": loss.item(), "ce": ce.item(), "kd": kd.item()})
    assert all(parameter.grad is None for parameter in teacher.parameters())
    verification = verify_prefixes(model.eval(), subset(valid, np.arange(16)),
                                   cfg["eval"]["fractions"], count=16)
    if verification["argmax_disagreements"]:
        raise AssertionError("Preflight cache predictions changed")
    environment = {"gpu": gpu, "torch": str(torch.__version__), "cuda": torch.version.cuda,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "parameters": count_parameters(model), "real_train_smoke_steps": losses,
                   "cache_verification": verification, "completed_utc": utc_now()}
    atomic_json(root / "preflight.json", environment)
    with (root / "requirements_frozen.txt").open("w") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    del teacher, model, optimizer
    torch.cuda.empty_cache()
    return environment


def execute(cfg, root, preflight_only=False):
    configure_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: no training or latency measurement started")
    progress(root, "prepare")
    cache = build_cache(cfg["data"])
    meta = load_meta(cache)
    freeze_protocol(root, cfg, cache, meta)
    partitions = prepare_partitions(root, cfg, meta, cache)
    train, valid = load_split(cache, "train").to("cuda"), load_split(cache, "valid").to("cuda")
    if not (root / "preflight.json").exists():
        progress(root, "gpu_preflight")
        preflight(cfg, train, valid, root)
    else:
        previous = read_json(root / "preflight.json")
        if previous["torch"] != str(torch.__version__) or previous["gpu"] != torch.cuda.get_device_name(0):
            raise RuntimeError("GPU/PyTorch environment changed after preflight; use a new run_name")
    if preflight_only:
        progress(root, "preflight_passed")
        return
    selection = subset(valid, partitions["model_selection"])
    baseline = train_arm(cfg, "baseline", train, selection, meta, root)
    baseline_traces = collect_traces(baseline, valid, np.arange(len(valid)), cfg,
        root / "baseline" / "valid_traces.npz", root, "valid_traces_baseline")
    calibrate_arm(baseline_traces, partitions, cfg, baseline, root / "baseline" / "agc_policy.json")
    targets = teacher_cache(baseline, train, root / "teacher_targets", cfg, root)
    kd = train_arm(cfg, "kd", train, selection, meta, root, teacher_targets=targets)
    # Training data and teacher targets are never needed during test.
    del train, selection
    torch.cuda.empty_cache()
    kd_traces = collect_traces(kd, valid, np.arange(len(valid)), cfg,
        root / "kd" / "valid_traces.npz", root, "valid_traces_kd")
    calibrate_arm(kd_traces, partitions, cfg, kd, root / "kd" / "agc_policy.json")
    del valid
    torch.cuda.empty_cache()
    test = load_split(cache, "test").to("cuda")
    for arm, checkpoint in (("baseline", baseline), ("kd", kd)):
        traces = collect_traces(checkpoint, test, np.arange(len(test)), cfg,
                                root / arm / "test_traces.npz", root, f"test_traces_{arm}")
        policy = read_json(root / arm / "agc_policy.json")
        evaluate_arm(checkpoint, test, traces, policy, cfg, root / arm / "test_costs", root, arm)
    progress(root, "report_and_audit")
    build_report(root, cfg)
    atomic_json(root / "COMPLETED.json", {"completed_utc": utc_now(), "report": "report.html",
                "results_sha256": sha256(root / "results.json"), "audit": "PASS"})
    progress(root, "completed", report=str(root / "report.html"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/agc_kd_20cls.yaml")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = run_dir(cfg)
    root.mkdir(parents=True, exist_ok=True)
    # Kernel lock releases after errors, process exits, or a VM restart.
    lock = (root / "pipeline.lock").open("a+")
    if os.name != "nt":
        import fcntl
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another study pipeline already holds this run directory")
    atomic_json(root / "process.json", {"pid": os.getpid(), "started_utc": utc_now(), "argv": sys.argv})
    if (root / "FAILED.json").exists():
        shutil.move(root / "FAILED.json", root / "FAILED.previous.json")
    try:
        execute(cfg, root, preflight_only=args.preflight_only)
    except BaseException as error:
        atomic_json(root / "FAILED.json", {"failed_utc": utc_now(), "error": str(error),
                                          "traceback": traceback.format_exc(),
                                          "progress": read_json(root / "progress.json") if (root / "progress.json").exists() else {}})
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
