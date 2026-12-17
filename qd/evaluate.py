"""Early prediction (early stopping) evaluation.

Run (from the repo root on the VM, after activating the virtual environment):
  python -m qd.evaluate --config configs/mamba_20cls.yaml              # full test set
  python -m qd.evaluate --config configs/mamba_20cls.yaml --limit 2000 # quick check

Team-wide protocol
  - Observation points: 10%, 20%, ..., 100% of the total number of points (qd.data.prefix_lengths)
  - Stopping policy: commit to the prediction once the max class probability at that point is at or above
                     the threshold (0.90). If it never gets there before 100%, use the prediction at 100%.
  - batch size 1

Two ways of counting compute and latency (both are actually run and recorded)
  streaming : keeps the state and processes only the newly arrived points. Points already seen are not recomputed.
              Possible for models that read in order, such as Mamba/GRU; the predictions equal those of recompute.
              Requires model.init_stream_state / step / classify.
  recompute : at each observation point, re-runs inference from scratch on the whole prefix seen so far.
              A baseline that applies equally to any model. Only model(x, last_only=True) is needed.
Both modes give the same predictions and the same stop points and differ only in cost (the agreement rate is
recorded in the results). The FLOPs of streaming are the compute this model actually needs. Latency depends on
the implementation: streaming calls the model once per point, recompute only once per observation point.

Common assumptions
  - FLOPs = points processed × FLOPs per point + number of readouts × classification head FLOPs (qd/flops.py)
  - If the number of seen points does not change between observation points (very short sketches), no new
    prediction is made.
  - Latency is the time for model compute + softmax + fetching the result to the CPU, on the GPU.
    Preprocessing such as input normalization is not included.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from qd.common import count_parameters, load_config, run_dir
from qd.data import SketchSplit, build_cache, load_meta, load_split, prefix_lengths
from qd.flops import flops_per_token, head_flops
from qd.model import build_model

MODE_LABEL = {"streaming": "상태 유지 (새 점만 처리)", "recompute": "시점마다 재추론"}


def fraction_predictions(logits: torch.Tensor, lengths: torch.Tensor, fractions) -> torch.Tensor:
    """Per-step logits [B, L, C] → predicted class at each observation fraction [B, K].

    In a causal model, the prediction after seeing only the first m points equals the output at position m-1,
    so it is enough to run inference once on the full sequence and pick out those positions.
    """
    last_index = prefix_lengths(lengths, fractions) - 1
    return logits.argmax(-1).gather(1, last_index)


@torch.inference_mode()
def accuracy_by_fraction(model, split: SketchSplit, fractions, batch_size: int) -> list[float]:
    """Accuracy when predicting at each observation fraction, without a stopping policy."""
    model.eval()
    correct = torch.zeros(len(fractions), device=split.points.device)
    for x, lengths, labels in split.batches(batch_size):
        preds = fraction_predictions(model(x), lengths, fractions)
        correct += (preds == labels.unsqueeze(1)).sum(0)
    return (correct / len(split)).tolist()


# --------------------------------------------------------------------------- #
# Two ways of running a stopping policy on a single sketch
#   Input: x [1, number of points, 3], n_obs [K] number of observed points at each observation point
#   Output: (stop index, prediction, probability, cumulative latency (s), points processed, number of readouts)
# --------------------------------------------------------------------------- #
def _read_top(logits: torch.Tensor) -> tuple[float, int]:
    """logits [1, C] → (max probability, its class). .item() waits for the GPU computation to finish."""
    top = logits.softmax(-1).max(-1)
    return top.values.item(), top.indices.item()


# ---- Stopping policies: (time index, feature, class probabilities, stop logit) → whether to stop, [1] bool tensor ----
class FixedThresholdPolicy:
    """Team-wide baseline rule: stop when the max class probability is at or above the threshold."""
    time_dependent = False  # same input gives the same decision at any time point
    flops = 0

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.label = f"Fixed threshold {threshold}"

    def __call__(self, k, feature, probs, stop_logit):
        return probs.max(-1).values >= self.threshold


class StopHeadPolicy:
    """ELECTS: stop when the stop probability from the model's stop head is at or above the cutoff."""
    time_dependent = False
    flops = 0  # the stop head cost is already included in head_flops in qd/flops.py

    def __init__(self, stop_prob: float):
        self.logit = math.log(stop_prob / (1 - stop_prob))
        self.label = f"ELECTS 정지 head (정지 확률 ≥ {stop_prob})"

    def __call__(self, k, feature, probs, stop_logit):
        return stop_logit >= self.logit


class DOSPolicy:
    """Deep Optimal Stopping: a separately trained stopping network for each observation point (qd/optimal_stopping.py)."""
    time_dependent = True  # uses a different network at each time point

    def __init__(self, path, device):
        from qd.optimal_stopping import StopNet
        saved = torch.load(path, map_location=device, weights_only=True)
        self.kind = saved["kind"]
        self.nets = torch.nn.ModuleList(
            StopNet(saved["d_in"], saved["hidden"]) for _ in range(saved["n_times"] - 1)).to(device)
        self.nets.load_state_dict(saved["nets"])
        self.nets.eval()
        self.flops = sum(m.in_features * m.out_features
                         for m in self.nets[0].modules() if isinstance(m, torch.nn.Linear))
        self.label = f"Deep Optimal Stopping (cost {saved['cost']}, 입력 {self.kind})"

    def __call__(self, k, feature, probs, stop_logit):
        if k >= len(self.nets):  # forced stop at the last time point
            return torch.ones(1, dtype=torch.bool, device=probs.device)
        parts = [probs, probs.sort(dim=-1, descending=True).values]  # same input as qd.optimal_stopping.build_states
        if self.kind == "feature+probs":
            parts.insert(0, feature)
        return self.nets[k](torch.cat(parts, dim=-1)) >= 0


def _decide(policy, k: int, readout) -> tuple[float, int, bool]:
    """Model output → (max probability, predicted class, whether to stop). Fetches the values from the GPU in one transfer."""
    feature, logits, stop_logit = readout
    probs = logits.softmax(-1)
    top = probs.max(-1)
    stop = policy(k, feature, probs, stop_logit)
    conf, pred, stop = torch.stack([top.values, top.indices.float(), stop.float()]).flatten().tolist()
    return conf, int(pred), bool(stop)


def _run_recompute(model, x, n_obs, policy, state=None):
    """At each observation point, re-runs inference from scratch on the first m points."""
    seen, readout, conf, pred, stop = 0, None, 0.0, -1, False
    latency, points_processed, n_readouts, n_decisions = 0.0, 0, 0, 0
    for k, m in enumerate(n_obs):
        m = int(m)
        new_points = m != seen
        if new_points or policy.time_dependent:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if new_points:  # re-run the model only when new points have arrived
                readout = model.readout(model.encode(x[:, :m], last_only=True))
                points_processed += m
                n_readouts += 1
                seen = m
            conf, pred, stop = _decide(policy, k, readout)
            latency += time.perf_counter() - t0
            n_decisions += 1
        if stop or k == len(n_obs) - 1:
            break
    return k, pred, conf, latency, points_processed, n_readouts, n_decisions, stop


def _run_streaming(model, x, n_obs, policy, state):
    """Keeps the state and processes, one at a time, only the points that arrived since the previous observation point."""
    for conv_state, ssm_state in state:  # new sketch, so clear the state
        conv_state.zero_()
        ssm_state.zero_()
    seen, readout, conf, pred, stop = 0, None, 0.0, -1, False
    latency, n_readouts, n_decisions = 0.0, 0, 0
    for k, m in enumerate(n_obs):
        m = int(m)
        new_points = m != seen
        if new_points or policy.time_dependent:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if new_points:
                for t in range(seen, m):  # new points only
                    hidden = model.step(x[:, t], state)
                readout = model.readout(hidden)
                n_readouts += 1
                seen = m
            conf, pred, stop = _decide(policy, k, readout)
            latency += time.perf_counter() - t0
            n_decisions += 1
        if stop or k == len(n_obs) - 1:
            break
    return k, pred, conf, latency, seen, n_readouts, n_decisions, stop


RUNNERS = {"recompute": _run_recompute, "streaming": _run_streaming}


@torch.inference_mode()
def early_stopping_eval(model, split: SketchSplit, indices: torch.Tensor, fractions,
                        policy, warmup_iters: int, mode: str) -> dict:
    """Actually runs the stopping policy with batch size 1 and keeps a per-sketch record."""
    model.eval()
    device = split.points.device
    n_obs = prefix_lengths(split.lengths, fractions).cpu().numpy()  # [N, K]
    run = RUNNERS[mode]
    state = model.init_stream_state(batch_size=1) if mode == "streaming" else None

    def sketch(i: int) -> torch.Tensor:
        return split.batch(torch.tensor([i], device=device))[0]  # [1, number of points, 3]

    # GPU warm-up: the first few runs are slow, so they are excluded from the measurement.
    for i in indices[:warmup_iters].tolist():
        run(model, sketch(i), n_obs[i], policy, state)

    n = len(indices)
    rec = {
        "stop_index": np.zeros(n, dtype=np.int64),        # index of the observation point where it stopped
        "pred": np.zeros(n, dtype=np.int64),
        "confidence": np.zeros(n, dtype=np.float64),
        "latency": np.zeros(n, dtype=np.float64),          # cumulative inference time until stopping (s)
        "points_processed": np.zeros(n, dtype=np.int64),   # number of points the model computed until stopping
        "n_readouts": np.zeros(n, dtype=np.int64),         # number of model readouts until stopping
        "n_decisions": np.zeros(n, dtype=np.int64),        # number of stopping-policy calls until stopping
        "stopped_by_policy": np.zeros(n, dtype=bool),      # whether the policy stopped it (rather than the forced stop)
    }
    for row, i in enumerate(indices.tolist()):
        (rec["stop_index"][row], rec["pred"][row], rec["confidence"][row], rec["latency"][row],
         rec["points_processed"][row], rec["n_readouts"][row], rec["n_decisions"][row],
         rec["stopped_by_policy"][row]) = run(model, sketch(i), n_obs[i], policy, state)
    return rec


@torch.inference_mode()
def single_pass_latency(model, split: SketchSplit, indices: torch.Tensor, warmup_iters: int) -> np.ndarray:
    """For reference: time (s) to run inference once on the completed sketch, without early stopping."""
    model.eval()
    device = split.points.device
    out = np.zeros(len(indices))
    for i in indices[:warmup_iters].tolist():  # warm-up
        _read_top(model(split.batch(torch.tensor([i], device=device))[0], last_only=True))
    for row, i in enumerate(indices.tolist()):
        x = split.batch(torch.tensor([i], device=device))[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _read_top(model(x, last_only=True))
        out[row] = time.perf_counter() - t0
    return out


def summarize(rec: dict, labels: np.ndarray, fractions, policy_flops: int,
              classes: list[str], per_token: int, head: int) -> dict:
    """Per-sketch records → team-wide metrics."""
    fractions = np.asarray(fractions)
    correct = rec["pred"] == labels
    stop_fraction = fractions[rec["stop_index"]]
    flops = (per_token * rec["points_processed"] + head * rec["n_readouts"]
             + policy_flops * rec["n_decisions"])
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
        "stopped_by_policy_rate": float(rec["stopped_by_policy"].mean()),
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
    """Formats the result summary as markdown for sharing with the team."""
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
        f"- 정지 정책: {es['policy']}",
        f"- 평가: batch size 1, {info['gpu']}, fp32, "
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
        row("강제 정지(100%) 전에 정책이 멈춘 비율", lambda s: f"{s['stopped_by_policy_rate']:.1%}"),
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
        "- 상태 유지: 상태를 이어 가며 새로 들어온 점만 하나씩 처리한다 (mamba-ssm의 step). "
        "시점마다 재추론: 그때까지의 prefix 전체를 처음부터 다시 추론한다. 두 방식 모두 실제로 실행해 측정했다.",
        "- FLOPs는 곱셈-덧셈 1회를 1로 세고(fvcore 기준), 활성화·정규화는 세지 않는다. "
        f"점 하나당 {r['flops_per_point']:,} FLOPs에 모델이 계산한 점 개수를 곱한다.",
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
    parser.add_argument("--policy", default="fixed", choices=["fixed", "stop_head", "dos"],
                        help="정지 정책: fixed(설정의 threshold), stop_head(ELECTS), dos(~/runs/<run>/dos_policy.pt)")
    parser.add_argument("--stop-prob", type=float, default=0.5, help="stop_head 정책의 정지 확률 기준")
    parser.add_argument("--modes", nargs="+", default=None, choices=["streaming", "recompute"],
                        help="설정 파일의 eval.modes 덮어쓰기")
    parser.add_argument("--tag", default=None, help="결과 파일 이름에 붙일 꼬리표 (eval_<split>_<tag>)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.modes:
        cfg["eval"]["modes"] = args.modes
    ec = cfg["eval"]
    out = run_dir(cfg)
    split_name = args.split or ec["split"]
    device = torch.device("cuda")

    # Model and data settings are taken as-is from the checkpoint saved at training time.
    ckpt = torch.load(args.checkpoint or out / "best.pt", map_location="cpu", weights_only=True)
    cache = build_cache(ckpt["config"]["data"])
    meta = load_meta(cache)
    split = load_split(cache, split_name).to(device)
    model = build_model(ckpt["config"]["model"], n_classes=len(meta["classes"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # The cache is stored in class order, so a subset to evaluate is sampled at random.
    indices = torch.arange(len(split))
    if args.limit and args.limit < len(split):
        rng = torch.Generator().manual_seed(cfg["seed"])
        indices = torch.randperm(len(split), generator=rng)[: args.limit].sort().values
    labels = split.labels[indices].cpu().numpy()
    n_points = split.lengths[indices].cpu().numpy()
    per_token, head = flops_per_token(model), head_flops(model)
    if args.policy == "fixed":
        policy = FixedThresholdPolicy(ec["threshold"])
    elif args.policy == "stop_head":
        policy = StopHeadPolicy(args.stop_prob)
    else:
        policy = DOSPolicy(out / "dos_policy.pt", device)

    curve = accuracy_by_fraction(model, split, ec["fractions"], cfg["train"]["eval_batch_size"])

    # Actually run the stopping policy in each mode
    records, seconds = {}, {}
    for mode in ec["modes"]:
        t0 = time.time()
        records[mode] = early_stopping_eval(model, split, indices, ec["fractions"],
                                            policy, ec["warmup_iters"], mode)
        seconds[mode] = round(time.time() - t0, 1)
    agreement = None
    if len(records) == 2:  # whether both modes make the same decisions (they can very rarely differ due to numerical error)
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
            "model": f"{ckpt['config']['model']['n_layers']}-layer Mamba, d_model {ckpt['config']['model']['d_model']}",
            "model_config": ckpt["config"]["model"],
            "n_params": count_parameters(model),
            "checkpoint_epoch": ckpt["epoch"],
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "eval_seconds": seconds,
        },
        "fractions": list(ec["fractions"]),
        "accuracy_by_fraction": curve,
        "flops_per_point": per_token,
        "head_flops": head,
        "single_pass": {  # without early stopping: run inference once on the completed sketch
            "accuracy": curve[-1],
            "flops_mean": float(per_token * n_points.mean() + head),
            "latency_ms_mean": float(full_latency.mean() * 1e3),
        },
        "early_stopping": {
            "policy": policy.label,
            "policy_flops_per_decision": policy.flops,
            "n_sketches": int(len(indices)),
            "decision_agreement": agreement,
            "modes": {
                mode: summarize(rec, labels, ec["fractions"], policy.flops,
                                meta["classes"], per_token, head)
                for mode, rec in records.items()
            },
        },
    }
    summary_path = out / "train_summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            result["info"]["train"] = json.load(f)

    suffix = (f"_{args.tag}" if args.tag else "") + (f"_limit{args.limit}" if args.limit else "")
    json_path = out / f"eval_{split_name}{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    markdown = to_markdown(result)
    Path(out / f"eval_{split_name}{suffix}.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"saved: {json_path}")


if __name__ == "__main__":
    main()
