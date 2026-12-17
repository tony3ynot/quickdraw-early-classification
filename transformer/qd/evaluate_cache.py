"""Paired FP32/batch-one recompute and chunked-KV-cache measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from qd.data import build_cache, load_meta, load_split, prefix_lengths
from qd.evaluate import _read_top, summarize
from qd.flops import cached_forward_flops, forward_flops
from qd.model import build_model


@torch.inference_mode()
def verify_prefixes(model, split, fractions, count=1000):
    generator = torch.Generator().manual_seed(0)
    indices = torch.randperm(len(split), generator=generator)[:min(count, len(split))]
    observations = prefix_lengths(split.lengths, fractions).cpu().numpy()
    state = model.init_kv_cache()
    maximum_logit_error, maximum_probability_error, checked, disagreements = 0., 0., 0, 0
    for index in indices.tolist():
        points = split.batch(torch.tensor([index], device=split.points.device))[0]
        state.reset()
        seen = 0
        for end in np.unique(observations[index]):
            end = int(end)
            reference = model(points[:, :end], last_only=True)
            cached = model.forward_cached(points[:, seen:end], state)
            torch.testing.assert_close(cached, reference, atol=1e-4, rtol=1e-4)
            maximum_logit_error = max(maximum_logit_error, (reference - cached).abs().max().item())
            maximum_probability_error = max(maximum_probability_error,
                (reference.softmax(-1) - cached.softmax(-1)).abs().max().item())
            disagreements += int((reference.argmax(-1) != cached.argmax(-1)).item())
            checked += 1
            seen = end
    return {"samples": len(indices), "unique_prefixes": checked,
            "max_abs_logit_error": maximum_logit_error,
            "max_abs_probability_error": maximum_probability_error,
            "argmax_disagreements": disagreements, "atol": 1e-4, "rtol": 1e-4}


@torch.inference_mode()
def run_one(model, points, observations, threshold, mode, cache):
    seen, confidence, prediction = 0, 0., -1
    latency, cost, processed, calls = 0., 0, 0, 0
    if mode == "cache":
        cache.reset()
    for stop, end in enumerate(observations):
        end = int(end)
        if end != seen:
            torch.cuda.synchronize()
            started = time.perf_counter()
            if mode == "cache":
                logits = model.forward_cached(points[:, seen:end], cache)
            else:
                logits = model(points[:, :end], last_only=True)
            confidence, prediction = _read_top(logits)
            latency += time.perf_counter() - started
            # Counting and logging are outside the timed region.
            if mode == "cache":
                cost += cached_forward_flops(model, end - seen, seen)
                processed += end - seen
            else:
                cost += forward_flops(model, end)
                processed += end
            calls += 1
            seen = end
        if confidence >= threshold or stop == len(observations) - 1:
            break
    return stop, prediction, confidence, latency, processed, calls, cost


def empty_records(count):
    return {name: np.zeros(count, dtype=dtype) for name, dtype in (
        ("stop_index", np.int64), ("pred", np.int64), ("confidence", np.float64),
        ("latency", np.float64), ("points_processed", np.int64),
        ("n_readouts", np.int64), ("cumulative_flops", np.int64))}


@torch.inference_mode()
def paired_evaluation(model, split, indices, fractions, threshold, warmup):
    observations = prefix_lengths(split.lengths, fractions).cpu().numpy()
    cache = model.init_kv_cache()
    device = split.points.device
    records = {mode: empty_records(len(indices)) for mode in ("recompute", "cache")}

    def points_for(index):
        return split.batch(torch.tensor([index], device=device))[0]

    for index in indices[:warmup].tolist():
        points = points_for(index)
        for mode in records:
            run_one(model, points, observations[index], threshold, mode, cache)
    started = time.perf_counter()
    for row, index in enumerate(indices.tolist()):
        points = points_for(index)
        # Alternate execution order to balance first/second execution effects.
        order = ("recompute", "cache") if row % 2 == 0 else ("cache", "recompute")
        for mode in order:
            values = run_one(model, points, observations[index], threshold, mode, cache)
            for name, value in zip(records[mode], values):
                records[mode][name][row] = value
        if (row + 1) % 5000 == 0 or row + 1 == len(indices):
            print(f"paired: {row+1:,}/{len(indices):,}, elapsed {time.perf_counter()-started:.1f}s", flush=True)
    return records, cache.allocated_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path.home() / "runs/transformer4_20cls")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=("test", "valid"), default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify-samples", type=int, default=1000)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    output = args.output_dir or args.run_dir / "cache_eval"
    output.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable: GPU latency measurement cannot proceed")
    if args.device == "cpu" and not args.verify_only:
        raise ValueError("CPU is supported for equivalence verification only; GPU latency requires CUDA")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint_path = args.run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    cache_dir = build_cache(cfg["data"])
    data_meta = load_meta(cache_dir)
    assert checkpoint["classes"] == data_meta["classes"]
    assert abs(checkpoint["scale"] - data_meta["scale"]) < 1e-12
    model = build_model(cfg["model"], len(checkpoint["classes"])).to(args.device).eval()
    model.load_state_dict(checkpoint["model"])
    fractions, threshold = cfg["eval"]["fractions"], cfg["eval"]["threshold"]
    valid = load_split(cache_dir, "valid").to(args.device)
    verification = verify_prefixes(model, valid, fractions, args.verify_samples)
    verification.update(device=args.device, torch=str(torch.__version__))
    (output / f"verification_{args.device}.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print("Prefix verification: " + json.dumps(verification), flush=True)
    if args.verify_only:
        return
    del valid
    split = load_split(cache_dir, args.split).to(args.device)
    indices = torch.arange(len(split))
    if args.limit is not None:
        indices = torch.randperm(len(split), generator=torch.Generator().manual_seed(0))[:args.limit].sort().values
    started = time.perf_counter()
    records, cache_bytes = paired_evaluation(model, split, indices, fractions, threshold,
                                             cfg["eval"]["warmup_iters"])
    elapsed = time.perf_counter() - started
    labels = split.labels[indices].cpu().numpy()
    first, second = records["recompute"], records["cache"]
    stop_equal, prediction_equal = first["stop_index"] == second["stop_index"], first["pred"] == second["pred"]
    mismatch = np.flatnonzero(~(stop_equal & prediction_equal))
    raw = {"indices": indices.numpy(), "labels": labels,
           "lengths": split.lengths[indices].cpu().numpy(), "fractions": np.asarray(fractions)}
    for mode, record in records.items():
        raw.update({f"{mode}_{name}": value for name, value in record.items()})
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    stem = f"eval_cache_{args.split}{suffix}"
    np.savez_compressed(output / f"{stem}.npz", **raw)
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = {
        "info": {"model": "4-layer Causal Transformer", "checkpoint_epoch": checkpoint["epoch"],
                 "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                 "classes": checkpoint["classes"], "split": args.split, "n_sketches": len(indices),
                 "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                 "cuda": torch.version.cuda, "python": platform.python_version(),
                 "batch_size": 1, "precision": "fp32", "allow_tf32": False,
                 "cpu_threads": torch.get_num_threads(), "source_commit": version,
                 "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                 "paired_elapsed_seconds": elapsed},
        "protocol": {"fractions": fractions, "threshold": threshold, "warmup_sketches_per_mode": cfg["eval"]["warmup_iters"],
                     "mode_order": "alternating_per_sketch", "mac_as_flops": 1,
                     "cache": "static per-layer K/V; new points grouped per observation interval",
                     "feedforward": "native ATen fused CUDA GELU path matched to TransformerEncoderLayer inference",
                     "cache_allocated_bytes": cache_bytes,
                     "cache_setup_timing": "allocation and length reset excluded; K/V updates included",
                     "cache_chunk_flops": "3Qd+L(4Qd^2+2Q(P+Q)d+2Qd*d_ff)+dC",
                     "timing": "model call + cache update + softmax/top1 + CPU result read; input preprocessing excluded"},
        "prefix_verification": verification,
        "agreement": {"same_stop_fraction": float(stop_equal.mean()),
                      "same_prediction": float(prediction_equal.mean()),
                      "same_stop_and_prediction": float((stop_equal & prediction_equal).mean()),
                      "mismatch_count": len(mismatch), "mismatch_sample_indices": indices.numpy()[mismatch].tolist(),
                      "max_stop_confidence_difference": float(np.abs(first["confidence"] - second["confidence"]).max())},
        "modes": {mode: summarize(record, labels, fractions, threshold, checkpoint["classes"], None, 0)
                  for mode, record in records.items()},
    }
    json_path = output / f"{stem}.json"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / f"{stem}.COMPLETED").write_text("complete\n", encoding="utf-8")
    print(json.dumps({"modes": result["modes"], "agreement": result["agreement"]}, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {json_path}", flush=True)


if __name__ == "__main__":
    main()
