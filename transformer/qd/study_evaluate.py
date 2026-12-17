"""Batch-one traces, independent calibration, and actual stopping-time costs."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from qd.agc import (accumulated_diagnostics, calibrate, deserialize_thresholds,
                    gap_losses, stop_indices)
from qd.data import prefix_lengths
from qd.evaluate import _read_top
from qd.evaluate_cache import empty_records, verify_prefixes
from qd.flops import cached_forward_flops, forward_flops
from qd.study_common import (atomic_json, digest_json, load_frozen_model, progress,
                             read_json, sha256)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


@torch.inference_mode()
def collect_traces(model_path, split, indices, cfg, output, root, stage):
    """Every distinct prefix recomputed, B=1 FP32; no future-point reliance."""
    output = Path(output)
    signature = digest_json({"checkpoint": sha256(model_path), "indices": list(map(int, indices)),
                             "fractions": cfg["eval"]["fractions"], "stage": stage})
    if output.exists() and output.with_suffix(".json").exists():
        meta = read_json(output.with_suffix(".json"))
        if meta["signature"] != signature or sha256(output) != meta["sha256"]:
            raise RuntimeError("Prediction trace provenance mismatch")
        return output
    model, _ = load_frozen_model(model_path, split.points.device)
    fractions = cfg["eval"]["fractions"]
    n, k, classes = len(indices), len(fractions), len(cfg["data"]["classes"])
    logits_all = np.zeros((n, k, classes), dtype=np.float32)
    confidence = np.zeros((n, k), dtype=np.float32)
    predictions = np.zeros((n, k), dtype=np.int64)
    observations = prefix_lengths(split.lengths, fractions).cpu().numpy()
    started = time.perf_counter()
    for row, index in enumerate(indices):
        index = int(index)
        points = split.batch(torch.tensor([index], device=split.points.device))[0]
        seen = -1
        for t, end in enumerate(observations[index]):
            end = int(end)
            if seen != end:
                logits = model(points[:, :end], last_only=True)
                probabilities = logits.float().softmax(-1)
                seen = end
            logits_all[row, t] = logits[0].cpu().numpy()
            confidence[row, t], predictions[row, t] = probabilities[0].max(-1)[0].item(), probabilities[0].argmax(-1).item()
        if (row+1) % 1000 == 0 or row+1 == n:
            progress(root, stage, samples=row+1, total=n, elapsed_seconds=time.perf_counter()-started)
            print(f"{stage}: {row+1:,}/{n:,}", flush=True)
    index_tensor = torch.as_tensor(indices, device=split.points.device)
    if not np.isfinite(logits_all).all() or not np.isfinite(confidence).all():
        raise FloatingPointError(f"Nonfinite prediction traces: {stage}")
    atomic_npz(output, indices=np.asarray(indices), labels=split.labels[index_tensor].cpu().numpy(),
               lengths=split.lengths[index_tensor].cpu().numpy(), observations=observations[indices],
               fractions=np.asarray(fractions), logits=logits_all, confidence=confidence, predictions=predictions)
    atomic_json(output.with_suffix(".json"), {"signature": signature, "sha256": sha256(output),
                "checkpoint_sha256": sha256(model_path), "batch_size": 1, "precision": "FP32",
                "execution": "each distinct prefix recomputed", "n": n,
                "elapsed_seconds": time.perf_counter()-started})
    return output


def calibrate_arm(trace_path, partitions, cfg, model_path, output):
    output = Path(output)
    signature = digest_json({"traces": sha256(trace_path), "study": cfg["study"],
                             "checkpoint": sha256(model_path)})
    if output.exists():
        value = read_json(output)
        if value["signature"] != signature:
            raise RuntimeError("Calibration provenance changed")
        return value
    with np.load(trace_path) as traces:
        if not np.array_equal(traces["indices"], np.arange(cfg["study"]["expected_valid"])):
            raise ValueError("Validation trace must preserve complete original valid indexing")
        parts = [{key: traces[key][partitions[name]] for key in ("confidence", "predictions", "labels")}
                 for name in ("screening", "calibration")]
    sc = cfg["study"]
    # Two backbones, each gets delta/2: simultaneous family error <= .05.
    value = calibrate(*parts, sc["agc_alpha"], sc["agc_delta_family"] / 2, sc["agc_grid_step"])
    value.update(signature=signature, checkpoint_sha256=sha256(model_path),
                 delta_family=sc["agc_delta_family"], family_size=2,
                 assumptions="Model/teacher/selection/screening independent of final calibration; i.i.d. calibration and deployment",
                 scope="Accumulated halt-time groups, not individual examples or exact halt times")
    atomic_json(output, value)
    return value


@torch.inference_mode()
def run_policy(model, points, observations, thresholds, mode, cache):
    seen, confidence, prediction = 0, 0., -1
    latency, cost, processed, calls = 0., 0, 0, 0
    if mode == "cache":
        cache.reset()
    for stop, end in enumerate(observations):
        end = int(end)
        # Count policy comparisons in latency, including duplicate observations.
        if points.is_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        if end != seen:
            if mode == "cache":
                logits = model.forward_cached(points[:, seen:end], cache)
            else:
                logits = model(points[:, :end], last_only=True)
            confidence, prediction = _read_top(logits)
        should_stop = confidence >= thresholds[stop] or stop == len(observations) - 1
        latency += time.perf_counter() - started
        if end != seen:
            cost += cached_forward_flops(model, end-seen, seen) if mode == "cache" else forward_flops(model, end)
            processed += end-seen if mode == "cache" else end
            calls += 1
            seen = end
        if should_stop:
            break
    return stop, prediction, confidence, latency, processed, calls, cost


def summarize_policy(record, labels, fractions):
    return {"stopping_accuracy": float((record["pred"] == labels).mean()),
            "mean_earliness": float(np.asarray(fractions)[record["stop_index"]].mean()),
            "mean_cumulative_flops": float(record["cumulative_flops"].mean()),
            "mean_cumulative_latency_ms": float(record["latency"].mean()*1000),
            "median_latency_ms": float(np.median(record["latency"])*1000),
            "p95_latency_ms": float(np.percentile(record["latency"], 95)*1000),
            "mean_readouts": float(record["n_readouts"].mean()),
            "n": len(labels)}


@torch.inference_mode()
def evaluate_arm(model_path, split, traces_path, calibration, cfg, output, root, arm):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    signature = digest_json({"checkpoint": sha256(model_path), "calibration": calibration,
                             "test_traces": sha256(traces_path), "eval": cfg["eval"]})
    if (output / "costs.json").exists():
        summary = read_json(output / "costs.json")
        if summary["signature"] != signature or sha256(output / "records.npz") != summary["records_sha256"]:
            raise RuntimeError("Stopping evaluation provenance mismatch")
        if any(count for key, count in summary["trace_decision_mismatches"].items() if key.endswith("_recompute")):
            raise RuntimeError("Recompute/trace decision mismatch; inspect preserved records")
        return summary
    if not split.points.is_cuda:
        raise RuntimeError("Production latency requires the L4 CUDA GPU")
    model, _ = load_frozen_model(model_path, split.points.device)
    verification = verify_prefixes(model, split, cfg["eval"]["fractions"], count=min(256, len(split)))
    if verification["argmax_disagreements"]:
        raise RuntimeError(f"Cache argmax mismatch: {verification}")
    atomic_json(output / "cache_verification.json", verification)
    fractions = cfg["eval"]["fractions"]
    policies = {"fixed": np.full(len(fractions), cfg["eval"]["threshold"]),
                "agc": deserialize_thresholds(calibration["thresholds"])}
    combinations = [(policy, mode) for policy in policies for mode in cfg["eval"]["modes"]]
    cache = model.init_kv_cache()
    records = {f"{policy}_{mode}": empty_records(len(split)) for policy, mode in combinations}
    observations = prefix_lengths(split.lengths, fractions).cpu().numpy()
    labels = split.labels.cpu().numpy()
    with np.load(traces_path) as trace_file:
        traces = {key: trace_file[key] for key in trace_file.files}
    assert np.array_equal(traces["indices"], np.arange(len(split)))
    assert np.array_equal(labels, traces["labels"])
    for row in range(min(cfg["eval"]["warmup_iters"], len(split))):
        points = split.batch(torch.tensor([row], device=split.points.device))[0]
        for policy, mode in combinations:
            run_policy(model, points, observations[row], policies[policy], mode, cache)
    disagreements = {key: 0 for key in records}
    expected = {policy: stop_indices(traces["confidence"], thresholds) for policy, thresholds in policies.items()}
    started = time.perf_counter()
    for row in range(len(split)):
        points = split.batch(torch.tensor([row], device=split.points.device))[0]
        # Cyclic counterbalancing of policy and inference-mode execution order.
        shift = row % len(combinations)
        order = combinations[shift:] + combinations[:shift]
        for policy, mode in order:
            key = f"{policy}_{mode}"
            values = run_policy(model, points, observations[row], policies[policy], mode, cache)
            for field, value in zip(records[key], values):
                records[key][field][row] = value
            expected_stop = expected[policy][row]
            disagreements[key] += int(values[0] != expected_stop or values[1] != traces["predictions"][row, expected_stop])
        if (row+1) % 1000 == 0 or row+1 == len(split):
            elapsed = time.perf_counter()-started
            progress(root, f"test_costs_{arm}", samples=row+1, total=len(split), elapsed_seconds=elapsed)
            print(f"test_costs_{arm}: {row+1:,}/{len(split):,}, {elapsed:.1f}s", flush=True)
    raw = {"labels": labels, "lengths": split.lengths.cpu().numpy(), "fractions": np.asarray(fractions)}
    for key, record in records.items():
        raw.update({f"{key}_{name}": value for name, value in record.items()})
    atomic_npz(output / "records.npz", **raw)
    summaries = {}
    for key, record in records.items():
        summaries[key] = summarize_policy(record, labels, fractions)
        # Use the actually executed prediction for cache numerical differences.
        losses = (traces["predictions"][:, -1] == labels) & (record["pred"] != labels)
        groups = []
        for t in range(len(fractions)):
            selected = record["stop_index"] <= t
            groups.append({"observation": fractions[t], "n": int(selected.sum()),
                           "harmful_gap": float(losses[selected].mean()) if selected.any() else None})
        summaries[key].update(harmful_gap=float(losses.mean()), accumulated_gap=groups)
    value = {"signature": signature, "checkpoint_sha256": sha256(model_path),
             "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
             "batch_size": 1, "precision": "FP32", "tf32": False, "cpu_threads": torch.get_num_threads(),
             "warmup_sketches": cfg["eval"]["warmup_iters"], "mac_equals_flops": 1,
             "cache_bytes": cache.allocated_bytes, "trace_decision_mismatches": disagreements,
             "cache_verification": verification, "conditions": summaries,
             "timing_scope": "Model + softmax/top1 + result device synchronization + policy comparison; preprocessing/drawing/loading/cache allocation/reset excluded",
             "flops_scope": "Linear and dense QK/AV MACs, last-position head; bias/norm/GELU/softmax/PE/residual/memory operations excluded",
             "records_sha256": sha256(output / "records.npz")}
    atomic_json(output / "costs.json", value)
    # Preserve records first, then fail loudly if any stopping decisions differ.
    if any(count for key, count in disagreements.items() if key.endswith("_recompute")):
        raise RuntimeError(f"Recompute decisions differ from traces: {disagreements}; records preserved")
    if any(disagreements.values()):
        print(f"Cache numerical decision differences (reported separately): {disagreements}", flush=True)
    return value
