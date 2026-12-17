"""Batch-1 early-classification evaluation, without mixed precision.

The two default modes differ only in inference execution: recompute runs each
prefix from a zero hidden state; stream_chunk keeps the hidden state and sends
only the newly observed points in one GRU call per observation. Optional
stream_token sends each newly observed point separately, with one head call per
observation. CUDA synchronization precedes each timed observation, and reading
confidence/prediction with .item() completes its GPU work.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

from qd_gru.common import count_parameters, load_config, run_dir
from qd_gru.data import SketchSplit, build_cache, load_meta, load_split, prefix_lengths
from qd_gru.flops import flops_per_point, head_flops
from qd_gru.model import GRUClassifier

MODE_LABEL = {
    "recompute": "prefix 전체 재추론",
    "stream_chunk": "hidden 재사용, 새 점 묶음 처리",
    "stream_token": "hidden 재사용, 새 점 개별 처리",
}


def fraction_predictions(logits, lengths, fractions):
    """Causal full-sequence outputs give the predictions for every prefix."""
    return logits.argmax(-1).gather(1, prefix_lengths(lengths, fractions) - 1)


@torch.inference_mode()
def accuracy_by_fraction(model, split, fractions, batch_size=1):
    """No stopping; all sketches at all observation points, in FP32."""
    if len(split) == 0:
        raise ValueError("Empty evaluation split")
    model.eval()
    correct = torch.zeros(len(fractions), dtype=torch.int64, device=split.points.device)
    for x, lengths, labels in split.batches(batch_size):
        preds = fraction_predictions(model(x), lengths, fractions)
        correct += (preds == labels[:, None]).sum(0)
    return (correct.double() / len(split)).cpu().tolist()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _read_top(logits):
    top = logits.float().softmax(-1).max(-1)
    return top.values.item(), top.indices.item()


def _zero_hidden(model, x):
    """Allocate/reset the initial state outside every timed interval."""
    gru = model.gru
    return x.new_zeros((gru.num_layers, 1, gru.hidden_size))


@torch.inference_mode()
def run_policy(model, x, n_obs, threshold=0.9, mode="recompute"):
    """One sketch; return the actual stop decision and accumulated costs.

    x must be a prepared FP32 [1, N, 3] tensor on the model device. Input
    preparation/slicing, initial hidden allocation, FLOPs accounting and warmup
    are excluded from latency. The Python model call, recurrent computation,
    readout, softmax/max and transfer of probability/class to CPU are included.
    """
    if mode not in MODE_LABEL:
        raise ValueError(f"Unsupported inference mode: {mode}")
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] < 1:
        raise ValueError("Evaluation requires a nonempty [1,N,3] sketch")
    n_obs = [int(m) for m in n_obs]
    if not n_obs or any(m < 1 or m > x.shape[1] for m in n_obs):
        raise ValueError("Observation lengths must be in [1,N]")
    if any(b < a for a, b in zip(n_obs, n_obs[1:])):
        raise ValueError("Observation lengths must be nondecreasing")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    model.eval()
    hidden_zero = _zero_hidden(model, x)
    hidden = hidden_zero
    seen, pred, confidence = 0, -1, 0.0
    latency, processed, readouts = 0.0, 0, 0
    for k, m in enumerate(n_obs):
        if m != seen:
            # Tensor views are prepared before timing, as input preparation.
            new_x = x[:, :m] if mode == "recompute" else x[:, seen:m]
            token_views = list(new_x.split(1, dim=1)) if mode == "stream_token" else None
            _sync(x.device)
            started = time.perf_counter()
            if mode == "recompute":
                logits = model(new_x, last_only=True, hidden=hidden_zero)
            elif mode == "stream_chunk":
                logits, hidden = model(new_x, last_only=True, hidden=hidden, return_hidden=True)
            else:
                for token in token_views:
                    feature, hidden = model.encode(token, hidden=hidden)
                logits = model.classify(feature[:, -1])
            confidence, pred = _read_top(logits)
            latency += time.perf_counter() - started
            processed += m if mode == "recompute" else m - seen
            readouts += 1
            seen = m
        if confidence >= threshold or k == len(n_obs) - 1:
            return {
                "stop_index": k,
                "pred": pred,
                "confidence": confidence,
                "latency": latency,
                "points_processed": processed,
                "n_readouts": readouts,
                "observed_points": m,
            }
    raise AssertionError("Unreachable stop policy state")


@torch.inference_mode()
def early_stopping_eval(model, split, fractions, threshold, warmup_iters, mode, progress_every=1000):
    """Every measured sample uses batch 1 and a fresh initial hidden state."""
    n_obs = prefix_lengths(split.lengths, fractions).cpu().numpy()
    device = split.points.device

    def sketch(i):
        return split.batch(torch.tensor([i], device=device))[0]

    warmup_count = min(int(warmup_iters), len(split))
    for i in range(warmup_count):
        run_policy(model, sketch(i), n_obs[i], threshold, mode)
    dtypes = {
        "stop_index": np.int64, "pred": np.int64, "confidence": np.float64,
        "latency": np.float64, "points_processed": np.int64,
        "n_readouts": np.int64, "observed_points": np.int64,
    }
    records = {name: np.empty(len(split), dtype=dtype) for name, dtype in dtypes.items()}
    for i in range(len(split)):
        item = run_policy(model, sketch(i), n_obs[i], threshold, mode)
        for name in records:
            records[name][i] = item[name]
        if progress_every and ((i + 1) % progress_every == 0 or i + 1 == len(split)):
            print(f"[{mode}] {i + 1:,}/{len(split):,} sketches", flush=True)
    return records


def summarize(records, labels, lengths, fractions, threshold, classes, model_cfg):
    fractions = np.asarray(fractions, dtype=np.float64)
    correct = records["pred"] == labels
    stop_fraction = fractions[records["stop_index"]]
    head = head_flops(model_cfg, len(classes))
    per_point = flops_per_point(model_cfg)
    costs = records["points_processed"] * per_point + records["n_readouts"] * head
    latency_ms = records["latency"] * 1000
    result = {
        "stopping_accuracy": float(correct.mean()),
        "mean_earliness": float(stop_fraction.mean()),
        "mean_actual_observed_fraction": float((records["observed_points"] / lengths).mean()),
        "cumulative_flops_mean": float(costs.mean()),
        "cumulative_latency_ms": {
            "mean": float(latency_ms.mean()),
            "median": float(np.median(latency_ms)),
            "p95": float(np.percentile(latency_ms, 95)),
        },
        "mean_points_processed": float(records["points_processed"].mean()),
        "mean_readouts": float(records["n_readouts"].mean()),
        "stopped_by_threshold_rate": float((records["confidence"] >= threshold).mean()),
        "stop_distribution": [], "per_class": [],
    }
    for k, f in enumerate(fractions):
        here = records["stop_index"] == k
        result["stop_distribution"].append({
            "fraction": float(f), "share": float(here.mean()),
            "accuracy": float(correct[here].mean()) if here.any() else None,
        })
    for c, name in enumerate(classes):
        here = labels == c
        if here.any():
            result["per_class"].append({
                "class": name, "n": int(here.sum()),
                "stopping_accuracy": float(correct[here].mean()),
                "mean_earliness": float(stop_fraction[here].mean()),
            })
    return result


def to_markdown(result):
    info, es = result["info"], result["early_stopping"]
    modes = list(es["modes"])
    subset = "전체 분할" if info["full_split"] else "부분집합 진단; 최종 보고용 전체 평가 아님"
    lines = [
        f"# {info['run_name']}: {info['split']} GRU 평가", "",
        f"- {info['device_name']}, batch size 1, FP32, TF32 False; {subset}",
        f"- 표본 {es['n_sketches']:,}/{info['n_split']:,}; 파라미터 {info['n_params']:,}; checkpoint epoch {info['checkpoint_epoch']}",
        f"- 최대 클래스 확률 ≥ {es['threshold']:.2f}인 최초 관찰 시점에 정지; 미도달 시 마지막 시점", "",
        "| 지표 | " + " | ".join(MODE_LABEL[m] for m in modes) + " |",
        "|---|" + "---|" * len(modes),
    ]
    metrics = [
        ("Stopping Accuracy", lambda s: f"{s['stopping_accuracy']:.2%}"),
        ("Mean Earliness (관찰 비율)", lambda s: f"{s['mean_earliness']:.2%}"),
        ("Cumulative FLOPs / sketch", lambda s: f"{s['cumulative_flops_mean'] / 1e6:.2f} M"),
        ("Cumulative Latency / sketch", lambda s: f"{s['cumulative_latency_ms']['mean']:.3f} ms"),
        ("Latency median / p95", lambda s: f"{s['cumulative_latency_ms']['median']:.3f} / {s['cumulative_latency_ms']['p95']:.3f} ms"),
    ]
    for label, formatter in metrics:
        lines.append(f"| {label} | " + " | ".join(formatter(es["modes"][m]) for m in modes) + " |")
    lines += ["", "| 관찰 비율 | " + " | ".join(f"{f:.0%}" for f in result["fractions"]) + " |",
              "|---|" + "---|" * len(result["fractions"]),
              "| 정확도 (정지 없이) | " + " | ".join(f"{a:.2%}" for a in result["accuracy_by_fraction"]) + " |", ""]
    for pair, agreement in es["decision_agreement"].items():
        lines.append(f"- {pair}의 정지 시점·클래스 동시 일치율: {agreement:.5%}")
    lines += ["", "측정 정의:",
              "- 진행률 f에서 ceil(N×f)개 점 관찰. 중복 prefix는 예측과 계산을 재사용한다.",
              "- Mean Earliness는 명목 관찰 비율 평균이다. 실제 관찰 점 비율 평균은 JSON에 별도 기록한다.",
              "- FLOPs: MAC 1회=1; 입력 projection, GRU의 세 gate 행렬곱, 분류 head 포함. Bias, sigmoid/tanh, gate 원소별 곱, LayerNorm, softmax 제외.",
              "- Latency: 모델 호출·forward·softmax/max·확률/클래스 CPU 읽기 포함. 데이터 준비·초기 hidden 할당·정규화·워밍업·연산량 집계 제외.",
              "- recompute는 매 관찰 시점 초기 hidden에서 prefix 전체를 다시 처리한다. stream_chunk는 hidden을 유지하며 새 점 묶음만 처리한다.",
              "- stream_token을 선택했다면 새 점마다 GRU를 호출하되 분류 head는 관찰 시점마다 한 번만 적용한다.",
              "- 모델은 causal이다. FP32 커널의 수치 오차로 모드 간 threshold 근처 결정이 달라질 수 있어 일치율을 기록한다.", ""]
    return "\n".join(lines)


def _select_split(split, indices):
    indices_device = indices.to(split.points.device)
    return SketchSplit(split.points[indices_device], split.lengths[indices_device],
                       split.labels[indices_device], split.scale)


def _check_checkpoint(cfg, checkpoint):
    trained_cfg = checkpoint["config"]
    classes = list(trained_cfg["data"]["classes"])
    if list(cfg["data"]["classes"]) != classes or list(checkpoint["classes"]) != classes:
        raise ValueError("Class order differs from the training checkpoint")
    if int(cfg["data"]["max_len"]) != int(trained_cfg["data"]["max_len"]):
        raise ValueError("max_len differs from the training checkpoint")
    if cfg["model"] != trained_cfg["model"]:
        raise ValueError("Model configuration differs from the training checkpoint")


def main():
    parser = argparse.ArgumentParser(description="2-layer GRU: batch-1 조기 분류 평가")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", choices=["valid", "test"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Seeded subset diagnostic; omit for final full test")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--modes", nargs="+", choices=list(MODE_LABEL), default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. Use the GPU VM, or --device cpu only for diagnostics.")
    torch.set_num_threads(int(cfg["eval"].get("cpu_threads", 2)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ec = cfg["eval"]
    fractions = [float(f) for f in ec["fractions"]]
    if (not fractions or fractions[0] <= 0 or not math.isclose(fractions[-1], 1.0)
            or any(b <= a for a, b in zip(fractions, fractions[1:]))):
        raise ValueError("Fractions must increase strictly from >0 through 1.0")
    modes = list(dict.fromkeys(args.modes or ec.get("modes", ["recompute", "stream_chunk"])))
    if not modes or any(m not in MODE_LABEL for m in modes):
        raise ValueError(f"Expected inference modes from {list(MODE_LABEL)}")
    threshold = float(ec.get("threshold", 0.9))
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1]")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    checkpoint_path = Path(args.checkpoint).expanduser() if args.checkpoint else out / "best.pt"
    # Read checkpoints produced by this project, without arbitrary pickle execution.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("smoke_only", False) and args.limit is None:
        raise ValueError("Smoke weights are diagnostic only; specify --limit for a small smoke evaluation")
    _check_checkpoint(cfg, checkpoint)
    cache = build_cache(cfg["data"])
    meta = load_meta(cache)
    if list(meta["classes"]) != list(checkpoint["classes"]):
        raise ValueError("Cache class order differs from checkpoint")
    if not math.isclose(float(meta["scale"]), float(checkpoint["scale"]), rel_tol=1e-10, abs_tol=0):
        raise ValueError("Cache coordinate normalization scale differs from checkpoint")
    split_name = args.split or ec.get("split", "test")
    full = load_split(cache, split_name)
    n_split = len(full)
    if not n_split:
        raise ValueError("The evaluation split is empty")
    indices = torch.arange(n_split)
    if args.limit is not None and args.limit < n_split:
        generator = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
        indices = torch.randperm(n_split, generator=generator)[:args.limit].sort().values
        split = _select_split(full, indices).to(device)
    else:
        split = full.to(device)
    del full
    model_cfg = checkpoint["config"]["model"]
    model = GRUClassifier(model_cfg, num_classes=len(meta["classes"])).to(device=device, dtype=torch.float32)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"Evaluating {len(split):,}/{n_split:,} {split_name} sketches on {device}; batch size 1, FP32", flush=True)
    curve = accuracy_by_fraction(model, split, fractions, batch_size=1)
    records, seconds = {}, {}
    warmup = int(ec.get("warmup_iters", 100))
    if warmup < 0:
        raise ValueError("warmup_iters cannot be negative")
    for mode in modes:
        started = time.perf_counter()
        records[mode] = early_stopping_eval(model, split, fractions, threshold, warmup, mode)
        seconds[mode] = time.perf_counter() - started
    agreement = {}
    for ia, a in enumerate(modes):
        for b in modes[ia + 1:]:
            ra, rb = records[a], records[b]
            agreement[f"{a} vs {b}"] = float(((ra["stop_index"] == rb["stop_index"]) & (ra["pred"] == rb["pred"])).mean())
    labels = split.labels.cpu().numpy()
    lengths = split.lengths.cpu().numpy()
    head = head_flops(model_cfg, len(meta["classes"]))
    result = {
        "info": {
            "run_name": cfg["run_name"], "split": split_name, "n_split": n_split,
            "full_split": len(split) == n_split, "n_classes": len(meta["classes"]), "classes": meta["classes"],
            "model": "2-layer unidirectional GRU", "model_config": model_cfg,
            "n_params": count_parameters(model), "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]), "seed": int(cfg.get("seed", 0)),
            "checkpoint_smoke_only": bool(checkpoint.get("smoke_only", False)),
            "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU",
            "python": platform.python_version(), "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "tf32": False, "precision": "FP32", "batch_size": 1,
            "cpu_threads": torch.get_num_threads(), "warmup_sketches_per_mode": min(warmup, len(split)),
            "normalization_scale": float(meta["scale"]), "mode_wall_seconds_including_warmup": seconds,
            "cpu_diagnostic": device.type == "cpu",
        },
        "fractions": fractions, "accuracy_by_fraction": curve,
        "flops_per_point": flops_per_point(model_cfg),
        "head_flops": head,
        "flops_convention": "1 MAC = 1 FLOP; matrix products only; excludes bias, normalization, activations, GRU gate elementwise products, and softmax",
        "early_stopping": {
            "threshold": threshold, "n_sketches": len(split), "decision_agreement": agreement,
            "modes": {mode: summarize(rec, labels, lengths, fractions, threshold, meta["classes"], model_cfg) for mode, rec in records.items()},
        },
    }
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    if device.type == "cpu":
        suffix += "_cpu_diagnostic"
    stem = out / f"eval_{split_name}{suffix}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = to_markdown(result)
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")
    arrays = {"split_indices": indices.numpy(), "labels": labels, "lengths": lengths}
    for mode, rec in records.items():
        arrays.update({f"{mode}_{key}": value for key, value in rec.items()})
    np.savez_compressed(str(stem) + "_records.npz", **arrays)
    print(markdown)
    print(f"saved: {stem}.json, {stem}.md, {stem}_records.npz", flush=True)


if __name__ == "__main__":
    main()
