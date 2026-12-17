"""Early prediction (early stopping) evaluation.

Run (from the repo root on the VM, with the virtualenv active):
  python -m qd.evaluate --config configs/mamba_20cls.yaml              # full test set
  python -m qd.evaluate --config configs/mamba_20cls.yaml --limit 2000 # quick check

Shared team protocol
  - observation points: 10%, 20%, ..., 100% of the sketch's points (qd.data.prefix_lengths)
  - stopping policy: commit to the prediction once the top class probability at that
                     point is >= threshold (0.90). If it never crosses by 100%, use
                     the prediction at 100%.
  - batch size 1

Two ways of counting compute and latency (both are actually run and recorded)
  streaming : keep state and process only newly arrived points; points already seen are
              not recomputed. Possible for models that read in order, such as Mamba/GRU,
              and gives the same predictions as recompute.
              Requires model.init_stream_state / step / classify.
  recompute : at each observation point, rerun inference from scratch on the whole prefix
              seen so far. A baseline that applies equally to any model; only needs
              model(x, last_only=True).
Both give the same predictions and stopping points and differ only in cost (the agreement
rate is recorded in the results). The streaming FLOPs are the compute this model actually
needs. Latency depends on the implementation: streaming calls the model once per point,
recompute calls it once per observation point.

Shared assumptions
  - FLOPs = points processed × FLOPs per point + number of predictions × head FLOPs (qd/flops.py)
  - if the number of seen points does not change between observation points (very short
    sketches), no new prediction is made.
  - latency is the GPU time for the model computation + softmax + copying the result to CPU.
    Preprocessing such as input normalization is not included.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from qd.common import count_parameters, load_config, run_dir
from qd.data import SketchSplit, build_cache, load_meta, load_split, prefix_lengths
from qd.flops import flops_per_token, forward_flops, head_flops
from qd.model import build_model
from qd.models.transformer import TransformerClassifier

MODE_LABEL = {"streaming": "상태 유지 (새 점만 처리)", "recompute": "시점마다 재추론"}


def fraction_predictions(logits: torch.Tensor, lengths: torch.Tensor, fractions) -> torch.Tensor:
    """Per-step logits [B, L, C] -> predicted class at each observation fraction [B, K].

    In a causal model the prediction from the first m points equals the output at
    position m-1, so one pass over the full sequence followed by indexing suffices.
    """
    last_index = prefix_lengths(lengths, fractions) - 1
    return logits.argmax(-1).gather(1, last_index)


@torch.inference_mode()
def accuracy_by_fraction(model, split: SketchSplit, fractions, batch_size: int,
                         indices: torch.Tensor | None = None) -> list[float]:
    """Accuracy when predicting at each observation fraction, with no stopping policy."""
    model.eval()
    correct = torch.zeros(len(fractions), device=split.points.device)
    if indices is None:
        indices = torch.arange(len(split), device=split.points.device)
    for start in range(0, len(indices), batch_size):
        x, lengths, labels = split.batch(indices[start:start + batch_size])
        preds = fraction_predictions(model(x), lengths, fractions)
        correct += (preds == labels.unsqueeze(1)).sum(0)
    return (correct / len(indices)).tolist()


# --------------------------------------------------------------------------- #
# Two ways of running the stopping policy on a single sketch
#   input:  x [1, n_points, 3], n_obs [K] observed point counts per observation point
#   output: (stop index, prediction, probability, cumulative latency (s), points processed, number of predictions)
# --------------------------------------------------------------------------- #
def _read_top(logits: torch.Tensor) -> tuple[float, int]:
    """logits [1, C] -> (top probability, its class). .item() waits for the GPU computation to finish."""
    top = logits.softmax(-1).max(-1)
    return top.values.item(), top.indices.item()


def _run_recompute(model, x, n_obs, threshold, state=None):
    """At each observation point, rerun inference from scratch on the first m points."""
    seen, conf, pred = 0, 0.0, -1
    latency, points_processed, n_readouts = 0.0, 0, 0
    for k, m in enumerate(n_obs):
        m = int(m)
        if m != seen:  # predict again only when new points have arrived
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            conf, pred = _read_top(model(x[:, :m], last_only=True))
            latency += time.perf_counter() - t0
            points_processed += m
            n_readouts += 1
            seen = m
        if conf >= threshold or k == len(n_obs) - 1:
            break
    return k, pred, conf, latency, points_processed, n_readouts


def _run_streaming(model, x, n_obs, threshold, state):
    """Keep state and process, one at a time, only the points that arrived since the previous observation point."""
    for conv_state, ssm_state in state:  # new sketch, so clear the state
        conv_state.zero_()
        ssm_state.zero_()
    seen, conf, pred = 0, 0.0, -1
    latency, n_readouts = 0.0, 0
    for k, m in enumerate(n_obs):
        m = int(m)
        if m != seen:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for t in range(seen, m):  # new points only
                feature = model.step(x[:, t], state)
            conf, pred = _read_top(model.classify(feature))
            latency += time.perf_counter() - t0
            n_readouts += 1
            seen = m
        if conf >= threshold or k == len(n_obs) - 1:
            break
    return k, pred, conf, latency, seen, n_readouts


RUNNERS = {"recompute": _run_recompute, "streaming": _run_streaming}


@torch.inference_mode()
def early_stopping_eval(model, split: SketchSplit, indices: torch.Tensor, fractions,
                        threshold: float, warmup_iters: int, mode: str) -> dict:
    """Actually run the stopping policy at batch size 1 and keep a per-sketch record."""
    model.eval()
    device = split.points.device
    n_obs = prefix_lengths(split.lengths, fractions).cpu().numpy()  # [N, K]
    run = RUNNERS[mode]
    state = model.init_stream_state(batch_size=1) if mode == "streaming" else None

    def sketch(i: int) -> torch.Tensor:
        return split.batch(torch.tensor([i], device=device))[0]  # [1, n_points, 3]

    # GPU warmup: the first few runs are slow, so they are excluded from the measurement.
    for i in indices[:warmup_iters].tolist():
        run(model, sketch(i), n_obs[i], threshold, state)

    n = len(indices)
    rec = {
        "stop_index": np.zeros(n, dtype=np.int64),        # index of the observation point where it stopped
        "pred": np.zeros(n, dtype=np.int64),
        "confidence": np.zeros(n, dtype=np.float64),
        "latency": np.zeros(n, dtype=np.float64),          # cumulative inference time until stopping (s)
        "points_processed": np.zeros(n, dtype=np.int64),   # points the model computed until stopping
        "n_readouts": np.zeros(n, dtype=np.int64),         # number of predictions read until stopping
        "cumulative_flops": np.zeros(n, dtype=np.int64),
    }
    costs = {m: forward_flops(model, m) for m in np.unique(n_obs[indices.numpy()])}
    per_token = flops_per_token(model) if mode == "streaming" else None
    started = time.time()
    for row, i in enumerate(indices.tolist()):
        (rec["stop_index"][row], rec["pred"][row], rec["confidence"][row], rec["latency"][row],
         rec["points_processed"][row], rec["n_readouts"][row]) = run(
            model, sketch(i), n_obs[i], threshold, state)
        # Cost accounting is outside the measured inference interval. Sum only
        # the unique prefixes actually executed before the stopping decision.
        if mode == "recompute":
            executed = np.unique(n_obs[i, :rec["stop_index"][row] + 1])
            rec["cumulative_flops"][row] = sum(costs[int(m)] for m in executed)
        else:
            rec["cumulative_flops"][row] = (
                per_token * rec["points_processed"][row]
                + head_flops(model) * rec["n_readouts"][row])
        if (row + 1) % 5000 == 0 or row + 1 == n:
            print(f"{mode}: {row + 1:,}/{n:,} sketches, {time.time() - started:.1f}s", flush=True)
    return rec


@torch.inference_mode()
def single_pass_latency(model, split: SketchSplit, indices: torch.Tensor, warmup_iters: int) -> np.ndarray:
    """For reference: time (s) for a single inference on the complete sketch, without early stopping."""
    model.eval()
    device = split.points.device
    out = np.zeros(len(indices))
    for i in indices[:warmup_iters].tolist():  # warmup
        _read_top(model(split.batch(torch.tensor([i], device=device))[0], last_only=True))
    for row, i in enumerate(indices.tolist()):
        x = split.batch(torch.tensor([i], device=device))[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _read_top(model(x, last_only=True))
        out[row] = time.perf_counter() - t0
    return out


def summarize(rec: dict, labels: np.ndarray, fractions, threshold: float,
              classes: list[str], per_token: int, head: int) -> dict:
    """Per-sketch records -> shared team metrics."""
    fractions = np.asarray(fractions)
    correct = rec["pred"] == labels
    stop_fraction = fractions[rec["stop_index"]]
    flops = rec.get("cumulative_flops")
    if flops is None:
        flops = per_token * rec["points_processed"] + head * rec["n_readouts"]
    latency_ms = rec["latency"] * 1e3

    result = {
        "stopping_accuracy": float(correct.mean()),
        "mean_earliness": float(stop_fraction.mean()),
        "cumulative_flops_mean": float(flops.mean()),
        "cumulative_latency_ms": {
            "mean": float(latency_ms.mean()),
            "median": float(np.median(latency_ms)),
            "p95": float(np.percentile(latency_ms, 95)),
        },
        "mean_points_processed": float(rec["points_processed"].mean()),
        "mean_readouts": float(rec["n_readouts"].mean()),
        "stopped_by_threshold_rate": float((rec["confidence"] >= threshold).mean()),
        "stop_distribution": [],
        "per_class": [],
    }
    for k, fraction in enumerate(fractions):
        here = rec["stop_index"] == k
        result["stop_distribution"].append({
            "fraction": float(fraction),
            "share": float(here.mean()),
            "accuracy": float(correct[here].mean()) if here.any() else None,
        })
    for c, name in enumerate(classes):
        here = labels == c
        if here.any():
            result["per_class"].append({
                "class": name,
                "n": int(here.sum()),
                "stopping_accuracy": float(correct[here].mean()),
                "mean_earliness": float(stop_fraction[here].mean()),
            })
    return result


def to_markdown(r: dict) -> str:
    """Format the result summary as markdown for sharing with the team."""
    es, info, single = r["early_stopping"], r["info"], r["single_pass"]
    modes = list(es["modes"])
    first = es["modes"][modes[0]]  # used for the stop-distribution and per-class tables (both modes make the same decisions)

    def row(name: str, value) -> str:
        return f"| {name} | " + " | ".join(value(es["modes"][m]) for m in modes) + " |"

    lines = [
        f"# {info['run_name']}: {info['split']} 평가 결과",
        "",
        "## 조건",
        f"- 데이터: 공식 Sketch-RNN QuickDraw 분할, {info['n_classes']}개 클래스, "
        f"{info['split']} {info['n_split']:,}개 중 {es['n_sketches']:,}개 평가",
        f"- 모델: {info['model']} (파라미터 {info['n_params']:,}개), 체크포인트 epoch {info['checkpoint_epoch']}",
        f"- 평가: batch size 1, {info['gpu']}, fp32, threshold {es['threshold']}, "
        f"관찰 시점 {len(r['fractions'])}개 ({r['fractions'][0]:.0%}~{r['fractions'][-1]:.0%})",
    ]
    if info.get("train"):
        t = info["train"]
        lines.append(f"- 학습: train {t['n_train']:,}개, {t['epochs_done']} epoch, "
                     f"{t['train_hours']:.2f}시간 ({t['gpu']}), best epoch {t['best_epoch']}")
    lines += [
        "",
        "## 조기 예측 지표",
        "| 지표 | " + " | ".join(MODE_LABEL[m] for m in modes) + " |",
        "|---|" + "---|" * len(modes),
        row("Stopping Accuracy", lambda s: f"{s['stopping_accuracy']:.2%}"),
        row("Mean Earliness", lambda s: f"{s['mean_earliness']:.1%}"),
        row("Cumulative FLOPs", lambda s: f"{s['cumulative_flops_mean'] / 1e6:.1f} M"),
        row("Cumulative Latency (평균)", lambda s: f"{s['cumulative_latency_ms']['mean']:.2f} ms"),
        row("Cumulative Latency (중앙값 / p95)",
            lambda s: f"{s['cumulative_latency_ms']['median']:.2f} / {s['cumulative_latency_ms']['p95']:.2f} ms"),
        row("정지까지 모델이 계산한 점 개수 (평균)", lambda s: f"{s['mean_points_processed']:.1f}"),
        row("정지까지 예측 횟수 (평균)", lambda s: f"{s['mean_readouts']:.2f}"),
        row("threshold를 넘겨서 멈춘 비율", lambda s: f"{s['stopped_by_threshold_rate']:.1%}"),
        "",
    ]
    if es.get("decision_agreement") is not None:
        lines.append(f"- 두 방식의 정지 시점과 예측이 일치한 스케치: {es['decision_agreement']:.3%} "
                     "(비용만 다르고 결정은 같다)")
    if "streaming" in es["modes"]:
        s = es["modes"]["streaming"]
        lines.append("- 상태 유지는 점 하나마다 모델을 호출한다: 점 하나당 평균 "
                     f"{s['cumulative_latency_ms']['mean'] / s['mean_points_processed']:.2f} ms")
    if "recompute" in es["modes"]:
        s = es["modes"]["recompute"]
        lines.append("- 재추론은 관찰 시점마다 한 번만 호출한다: 호출 한 번당 평균 "
                     f"{s['cumulative_latency_ms']['mean'] / s['mean_readouts']:.2f} ms")
    lines += [
        "",
        "참고 (조기 정지 없이 완성된 스케치를 한 번 추론): "
        f"정확도 {single['accuracy']:.2%}, FLOPs {single['flops_mean'] / 1e6:.1f} M, "
        f"지연 {single['latency_ms_mean']:.2f} ms",
        "",
        "## 관찰 비율별 정확도 (정지 정책 없이 그 시점에 예측)",
        "| 관찰 비율 | " + " | ".join(f"{f:.0%}" for f in r["fractions"]) + " |",
        "|---|" + "---|" * len(r["fractions"]),
        "| 정확도 | " + " | ".join(f"{a:.1%}" for a in r["accuracy_by_fraction"]) + " |",
        "",
        "## 정지 시점 분포",
        "| 정지 시점 | 비율 | 그 시점에 멈춘 스케치의 정확도 |",
        "|---|---|---|",
    ]
    for d in first["stop_distribution"]:
        acc = "-" if d["accuracy"] is None else f"{d['accuracy']:.1%}"
        lines.append(f"| {d['fraction']:.0%} | {d['share']:.1%} | {acc} |")
    lines += ["", "## 클래스별", "| 클래스 | 개수 | Stopping Accuracy | Mean Earliness |", "|---|---|---|---|"]
    for c in first["per_class"]:
        lines.append(f"| {c['class']} | {c['n']} | {c['stopping_accuracy']:.1%} | {c['mean_earliness']:.1%} |")
    lines += [
        "",
        "## 측정 가정",
        "- 관찰 비율 f 시점에는 앞에서부터 ceil(점 개수 × f)개(최소 1개)의 점을 본다.",
        "- 재추론은 관찰 시점마다 prefix 전체를 다시 실행한다. 동일한 길이의 prefix는 재사용한다.",
        "- FLOPs는 곱셈-덧셈 1회를 1로 세고(fvcore 기준), 활성화·정규화는 세지 않는다. "
        + r.get("flops_counting", f"점당 FLOPs: {r['flops_per_point']}"),
        "- 지연 시간은 모델 계산 + softmax + 결과를 CPU로 가져오는 시간이며 전처리는 제외했다.",
        "- 모델은 causal이어서 각 시점의 예측에 그 뒤의 점을 쓰지 않는다. "
        "단, 원본 데이터의 좌표는 완성된 스케치 기준으로 0~255로 맞춰져 있다 (README의 '알려진 한계').",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="조기 예측 평가")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None, help="기본값: ~/runs/<run_name>/best.pt")
    parser.add_argument("--split", default=None, choices=["valid", "test"])
    parser.add_argument("--limit", type=int, default=None, help="무작위로 이 개수만 평가 (빠른 확인용)")
    parser.add_argument("--run-name", default=None, help="설정 파일의 run_name 덮어쓰기")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    ec = cfg["eval"]
    if ec.get("batch_size", 1) != 1:
        raise ValueError("The shared evaluation protocol requires batch size 1")
    out = run_dir(cfg)
    split_name = args.split or ec["split"]
    device = torch.device("cuda")

    # Use the model and data config saved in the checkpoint at training time as is.
    ckpt = torch.load(args.checkpoint or out / "best.pt", map_location="cpu", weights_only=True)
    cache = build_cache(ckpt["config"]["data"])
    meta = load_meta(cache)
    split = load_split(cache, split_name).to(device)
    model = build_model(ckpt["config"]["model"], n_classes=len(meta["classes"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # The cache is stored in class order, so a subset is sampled at random.
    indices = torch.arange(len(split))
    if args.limit and args.limit < len(split):
        rng = torch.Generator().manual_seed(cfg["seed"])
        indices = torch.randperm(len(split), generator=rng)[: args.limit].sort().values
    labels = split.labels[indices].cpu().numpy()
    n_points = split.lengths[indices].cpu().numpy()
    is_transformer = isinstance(model, TransformerClassifier)
    per_token = None if is_transformer else flops_per_token(model)
    head = head_flops(model)

    print(f"Evaluating {len(indices):,} {split_name} sketches, batch size 1, FP32", flush=True)
    curve = accuracy_by_fraction(model, split, ec["fractions"], 1, indices)
    print("Accuracy-by-fraction completed", flush=True)

    # Actually run the stopping policy in each mode
    records, seconds = {}, {}
    for mode in ec["modes"]:
        t0 = time.time()
        records[mode] = early_stopping_eval(model, split, indices, ec["fractions"],
                                            ec["threshold"], ec["warmup_iters"], mode)
        seconds[mode] = round(time.time() - t0, 1)
    agreement = None
    if len(records) == 2:  # whether both modes make the same decisions (numerical error can very rarely make them differ)
        a, b = records.values()
        agreement = float(((a["stop_index"] == b["stop_index"]) & (a["pred"] == b["pred"])).mean())
    full_latency = single_pass_latency(model, split, indices, ec["warmup_iters"])

    result = {
        "info": {
            "run_name": cfg["run_name"],
            "split": split_name,
            "n_split": len(split),
            "n_classes": len(meta["classes"]),
            "classes": meta["classes"],
            "model": (f"{ckpt['config']['model']['n_layers']}-layer "
                      f"{'Transformer' if is_transformer else 'Mamba'}, "
                      f"d_model {ckpt['config']['model']['d_model']}"),
            "model_config": ckpt["config"]["model"],
            "n_params": count_parameters(model),
            "checkpoint_epoch": ckpt["epoch"],
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "cpu_threads": torch.get_num_threads(),
            "batch_size": 1,
            "precision": "fp32",
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "eval_seconds": seconds,
        },
        "fractions": list(ec["fractions"]),
        "accuracy_by_fraction": curve,
        "flops_per_point": per_token,
        "head_flops": head,
        "flops_counting": (
            "dense attention 기준 F(T)=3Td+L(4Td²+2T²d+2Td·d_ff)+dC를 실행한 prefix마다 합산한다. "
            "마스킹된 attention도 dense 행렬 연산으로 계산한다."
            if is_transformer else f"점당 {per_token:,} FLOPs × 처리한 점 개수 + 분류 head 비용."),
        "single_pass": {  # without early stopping: one inference on the complete sketch
            "accuracy": curve[-1],
            "flops_mean": float(np.mean([forward_flops(model, int(n)) for n in n_points])),
            "latency_ms_mean": float(full_latency.mean() * 1e3),
        },
        "early_stopping": {
            "threshold": ec["threshold"],
            "n_sketches": int(len(indices)),
            "decision_agreement": agreement,
            "modes": {
                mode: summarize(rec, labels, ec["fractions"], ec["threshold"],
                                meta["classes"], per_token, head)
                for mode, rec in records.items()
            },
        },
    }
    summary_path = out / "train_summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            result["info"]["train"] = json.load(f)

    suffix = f"_limit{args.limit}" if args.limit else ""
    raw = {"indices": indices.numpy(), "labels": labels, "lengths": n_points,
           "fractions": np.asarray(ec["fractions"])}
    for mode, rec in records.items():
        raw.update({f"{mode}_{key}": value for key, value in rec.items()})
    np.savez_compressed(out / f"predictions_{split_name}{suffix}.npz", **raw)
    json_path = out / f"eval_{split_name}{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    markdown = to_markdown(result)
    Path(out / f"eval_{split_name}{suffix}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"saved: {json_path}")


if __name__ == "__main__":
    main()
