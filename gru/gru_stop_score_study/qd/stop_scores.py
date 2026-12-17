"""Follow-up study: what should the stop score be trained on? (B0~B4)

The classifier is frozen. On top of the saved per-observation-point predictions, only a small network
(the stop-score head) is trained to judge "is it OK to stop now?". The stop thresholds of all conditions
are calibrated with the same AGC settings.

  Cond  Training target               Input               Stop score
  B0    none                          -                   Max Softmax (existing AGC baseline)
  B1    Correctness                   current point       q_C
  B2    Correctness                   current + history   q_C
  B3    Harmful Risk                  current point       1 − q_H
  B4    Harmful Risk                  current + history   1 − q_H

  Correctness  z_C[t] = 1(prediction at point t == label)
  Harmful Risk z_H[t] = 1(full-sketch prediction == label  and  prediction at point t != label)
  The full-sketch prediction and the label are used only for training targets and evaluation, never as head input.

Data usage (follows the split made by the teammate in charge of the Transformer)
  train 1,400,000       head training
  valid model_selection head checkpoint selection (10,000)
  valid screening       AGC threshold candidate search (20,000)
  valid calibration     AGC final hypothesis test (20,000, independent of screening)
  test 50,000           final evaluation. This data has already been used in several analyses, so the results are exploratory.

Run (from the repo root on the VM):
  python -m qd.stop_scores --config configs/stop_score_study_transformer.yaml
Output: <out_dir>/<name>/results.json, summary.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.stats import rankdata

from qd import agc
from qd.policies import stopping_metrics

CONDITIONS = {  # name: (training target, whether past history is used)
    "B1": ("correctness", False),
    "B2": ("correctness", True),
    "B3": ("harmful", False),
    "B4": ("harmful", True),
}
LABELS = {
    "B0": "Max Softmax (학습 없음)",
    "B1": "Correctness, 현재",
    "B2": "Correctness, 현재 + 이력",
    "B3": "Harmful Risk, 현재",
    "B4": "Harmful Risk, 현재 + 이력",
}


# --------------------------------------------------------------------------- #
# 1. Reading saved predictions
# --------------------------------------------------------------------------- #
def load_traces(spec: dict) -> dict:
    """Per-observation-point predictions → {"logits": [N, K, C] float32, "labels": [N]}.

    format
      npz       : .npz file holding logits, labels (+ indices) (valid/test from the Transformer handoff)
      npy_dir   : folder holding logits.npy, labels.npy (output of export_train_logits.py)
      mamba_obs : obs_<split>.npz made by qd/dump.py
    """
    path = Path(spec["path"]).expanduser()
    if spec["format"] == "npy_dir":
        out = {"logits": np.load(path / "logits.npy"), "labels": np.load(path / "labels.npy")}
    else:
        with np.load(path) as f:
            out = {"logits": f["logits"].astype(np.float32), "labels": f["labels"].astype(np.int64)}
            if "indices" in f.files:
                out["indices"] = f["indices"]
    out["indices"] = out.get("indices", np.arange(len(out["labels"])))
    return out


def targets(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Correctness [N, K], Harmful Risk [N, K])."""
    correct = logits.argmax(-1) == labels[:, None]
    return correct, correct[:, -1:] & ~correct


# --------------------------------------------------------------------------- #
# 2. Head input: only predictions up to that point are used (no values from later points)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def build_features(logits: torch.Tensor, history: bool) -> torch.Tensor:
    """logits [N, K, C] → input [N, K, F].

    Current point: probabilities sorted in descending order, per-class probabilities, margin (top-1 − top-2),
                   entropy, one-hot of the observation point
    History: change from the previous point, and values summarizing how stable the predictions have been so far
    """
    n, k, c = logits.shape
    p = logits.float().softmax(-1)
    ordered = p.sort(-1, descending=True).values
    conf, margin = ordered[..., 0], ordered[..., 0] - ordered[..., 1]
    entropy = -(p * p.clamp_min(1e-12).log()).sum(-1) / np.log(c)
    when = torch.eye(k, device=logits.device).unsqueeze(0).expand(n, k, k)
    parts = [ordered, p, margin.unsqueeze(-1), entropy.unsqueeze(-1), when]
    if history:
        pred = p.argmax(-1)
        # Before the first observation, use "no information" (uniform distribution).
        prev_p = torch.cat([torch.full_like(p[:, :1], 1.0 / c), p[:, :-1]], dim=1)
        prev_ordered = prev_p.sort(-1, descending=True).values
        prev_conf, prev_margin = prev_ordered[..., 0], prev_ordered[..., 0] - prev_ordered[..., 1]
        changed = torch.zeros_like(conf)
        changed[:, 1:] = (pred[:, 1:] != pred[:, :-1]).float()          # whether the predicted class changed from the previous point
        streak = torch.zeros_like(conf)                                   # number of consecutive points with the same prediction
        for t in range(1, k):
            streak[:, t] = (streak[:, t - 1] + 1) * (1 - changed[:, t])
        steps = torch.arange(1, k + 1, device=logits.device, dtype=torch.float32)
        hist = [
            prev_conf, conf - prev_conf, prev_margin, margin - prev_margin,
            changed, changed.cumsum(1) / k, streak / k,
            prev_p.gather(-1, pred.unsqueeze(-1)).squeeze(-1),            # how much the previous point believed the currently predicted class
            (p - prev_p).abs().sum(-1) / 2,                               # how much the probability distribution changed from the previous point
            conf.cummax(1).values, conf.cumsum(1) / steps,                # max and mean confidence so far
        ]
        parts.append(torch.stack(hist, dim=-1))
    return torch.cat(parts, dim=-1)


# --------------------------------------------------------------------------- #
# 3. Training the stop-score head
# --------------------------------------------------------------------------- #
class ScoreHead(nn.Module):
    def __init__(self, d_in: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_head(x_train, z_train, x_select, z_select, hp: dict, seed: int):
    """Trains with BCE on randomly sampled (time point, sketch) pairs and keeps the state with the lowest BCE on the selection data."""
    torch.manual_seed(seed)
    rng = torch.Generator(device=x_train.device).manual_seed(seed)
    flat_x, flat_z = x_train.reshape(-1, x_train.shape[-1]), z_train.reshape(-1)
    head = ScoreHead(flat_x.shape[1], hp["hidden"]).to(x_train.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    total = int(hp["epochs"] * len(flat_z) / hp["batch_size"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total)
    best, best_state, history = float("inf"), None, []
    for step in range(1, total + 1):
        idx = torch.randint(0, len(flat_z), (hp["batch_size"],), device=flat_x.device, generator=rng)
        loss = F.binary_cross_entropy_with_logits(head(flat_x[idx]), flat_z[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % hp["eval_every"] == 0 or step == total:
            with torch.no_grad():
                select_bce = F.binary_cross_entropy_with_logits(head(x_select), z_select).item()
            history.append({"step": step, "select_bce": select_bce})
            if select_bce < best:
                best = select_bce
                best_state = {name: value.clone() for name, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.eval(), {"best_select_bce": best, "steps": total, "history": history}


# --------------------------------------------------------------------------- #
# 4. Evaluation tools
# --------------------------------------------------------------------------- #
def auroc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """AUROC of higher scores indicating positives (rank-based)."""
    positive = positive.astype(bool).ravel()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(score.ravel())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate_policy(score: np.ndarray, thresholds, data: dict) -> tuple[dict, np.ndarray]:
    preds = data["logits"].argmax(-1)
    stops = agc.stop_indices(score, agc.deserialize_thresholds(thresholds))
    return stopping_metrics(stops, preds, data["labels"], data["fractions"]), stops


def paired_bootstrap(stops_a, stops_b, data: dict, repeats: int, seed: int) -> dict:
    """Resamples the same test sketches with replacement to get a 95% interval for the difference condition A − reference B."""
    preds, labels, fractions = data["logits"].argmax(-1), data["labels"], data["fractions"]
    rows = np.arange(len(labels))
    acc = (preds[rows, stops_a] == labels).astype(np.float64) - (preds[rows, stops_b] == labels)
    earl = fractions[stops_a] - fractions[stops_b]
    rng = np.random.default_rng(seed)
    acc_diffs, earl_diffs = np.empty(repeats), np.empty(repeats)
    for i in range(repeats):
        sample = rng.integers(0, len(labels), len(labels))
        acc_diffs[i], earl_diffs[i] = acc[sample].mean(), earl[sample].mean()
    return {"accuracy_diff": float(acc.mean()), "accuracy_ci95": np.percentile(acc_diffs, [2.5, 97.5]).tolist(),
            "earliness_diff": float(earl.mean()), "earliness_ci95": np.percentile(earl_diffs, [2.5, 97.5]).tolist()}


# --------------------------------------------------------------------------- #
# 5. Running the experiment
# --------------------------------------------------------------------------- #
def run(cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fractions = np.asarray(cfg["fractions"], dtype=np.float64)
    hp, ac = cfg["heads"], cfg["agc"]

    train = load_traces(cfg["traces"]["train"])
    valid = load_traces(cfg["traces"]["valid"])
    test = load_traces(cfg["traces"]["test"])
    test["fractions"] = fractions

    # Partitions within valid: the file holds "original cache row numbers", so map them to rows of the prediction file.
    row_of = {int(original): row for row, original in enumerate(valid["indices"])}
    with np.load(Path(cfg["partitions"]).expanduser()) as f:
        parts = {name: np.array([row_of[int(i)] for i in f[name]]) for name in f.files}

    def subset(name: str) -> dict:
        rows = parts[name]
        return {"logits": valid["logits"][rows], "labels": valid["labels"][rows], "fractions": fractions}

    select, screen, calib = subset("model_selection"), subset("screening"), subset("calibration")
    splits = {"select": select, "screen": screen, "calib": calib, "test": test}

    def confidence(data: dict) -> np.ndarray:
        z = torch.from_numpy(data["logits"]).float().softmax(-1)
        return z.max(-1).values.numpy()

    def calibrate(score_by_split: dict, delta: float) -> dict:
        pack = lambda name: {"confidence": score_by_split[name], "predictions": splits[name]["logits"].argmax(-1),
                             "labels": splits[name]["labels"]}
        return agc.calibrate(pack("screen"), pack("calib"), ac["alpha"], delta, ac["grid_step"])

    result = {"name": cfg["name"], "config": cfg, "n": {k: int(len(v["labels"])) for k, v in splits.items()},
              "n_train": int(len(train["labels"])), "conditions": {}, "labels": LABELS}

    # ---- B0: Max Softmax ----
    conf = {name: confidence(data) for name, data in splits.items()}
    policy = calibrate(conf, ac["delta"])
    metrics, stops_b0 = evaluate_policy(conf["test"], policy["thresholds"], test)
    result["conditions"]["B0"] = {"thresholds": policy["thresholds"], "candidate_thresholds": policy["candidate_thresholds"],
                                  "test": metrics}
    if ac.get("reference_delta"):  # to check that the teammate's earlier AGC result (different δ) is reproduced
        ref = calibrate(conf, ac["reference_delta"])
        result["reference_b0"] = {"delta": ac["reference_delta"], "thresholds": ref["thresholds"],
                                  "test": evaluate_policy(conf["test"], ref["thresholds"], test)[0]}
    fixed = np.full(len(fractions), 0.9)  # team-wide baseline rule (for reference)
    result["fixed_0.9"] = stopping_metrics(agc.stop_indices(conf["test"], fixed), test["logits"].argmax(-1),
                                           test["labels"], fractions)

    # ---- B1~B4: stop-score heads ----
    z_correct, z_harmful = targets(train["logits"], train["labels"])
    train_logits = torch.from_numpy(train["logits"]).to(device)
    z_train = {"correctness": torch.from_numpy(z_correct).float().to(device),
               "harmful": torch.from_numpy(z_harmful).float().to(device)}
    features = {}
    for use_history in (False, True):
        features[use_history] = {
            "train": build_features(train_logits, use_history),
            **{name: build_features(torch.from_numpy(data["logits"]).to(device), use_history)
               for name, data in splits.items()},
        }
    del train_logits
    eval_targets = {name: targets(data["logits"], data["labels"]) for name, data in splits.items()}

    for cond, (target, use_history) in CONDITIONS.items():
        feats = features[use_history]
        z_select = torch.from_numpy(eval_targets["select"][0 if target == "correctness" else 1]).float().to(device)
        runs = []
        for seed in hp["seeds"]:
            t0 = time.time()
            head, log = train_head(feats["train"], z_train[target], feats["select"], z_select, hp, seed)
            with torch.no_grad():
                prob = {name: torch.sigmoid(head(feats[name])).cpu().numpy() for name in splits}
            # AGC assumes "higher score = safer to stop", so the risk probability is subtracted from 1.
            score = prob if target == "correctness" else {name: 1.0 - value for name, value in prob.items()}
            policy = calibrate(score, ac["delta"])
            metrics, stops = evaluate_policy(score["test"], policy["thresholds"], test)
            correct_test, harmful_test = eval_targets["test"]
            runs.append({
                "seed": seed, "thresholds": policy["thresholds"], "candidate_thresholds": policy["candidate_thresholds"],
                "test": metrics, "head": {k: v for k, v in log.items() if k != "history"},
                "auroc_correctness": auroc(score["test"][:, :-1], correct_test[:, :-1]),
                "auroc_not_harmful": auroc(score["test"][:, :-1], ~harmful_test[:, :-1]),
                "vs_B0": paired_bootstrap(stops, stops_b0, test, cfg["bootstrap"]["repeats"], cfg["bootstrap"]["seed"]),
                "seconds": round(time.time() - t0, 1),
            })
            print(f"{cond} seed {seed}: acc {metrics['stopping_accuracy']:.4f} earliness {metrics['mean_earliness']:.4f} "
                  f"harmful {metrics['harmful_gap']:.4f} ({runs[-1]['seconds']}s)", flush=True)
        result["conditions"][cond] = {"target": target, "history": use_history,
                                      "n_features": int(feats["train"].shape[-1]), "runs": runs}

    correct_test, harmful_test = eval_targets["test"]
    result["conditions"]["B0"]["auroc_correctness"] = auroc(conf["test"][:, :-1], correct_test[:, :-1])
    result["conditions"]["B0"]["auroc_not_harmful"] = auroc(conf["test"][:, :-1], ~harmful_test[:, :-1])
    return result


def to_markdown(r: dict) -> str:
    cfg, ac = r["config"], r["config"]["agc"]

    def fmt_thr(values) -> str:
        return " | ".join("금지" if v is None else f"{v:.3f}" for v in values)

    def mean_std(values) -> str:
        return f"{np.mean(values):.2%} ± {np.std(values):.2%}" if len(values) > 1 else f"{values[0]:.2%}"

    b0 = r["conditions"]["B0"]
    lines = [
        f"# {r['name']}: 정지 점수 학습 목표 비교 (B0~B4)",
        "",
        "## 조건",
        f"- head 학습 train {r['n_train']:,}개, head 선택 {r['n']['select']:,}개, AGC screening {r['n']['screen']:,}개, "
        f"AGC calibration {r['n']['calib']:,}개, 최종 평가 test {r['n']['test']:,}개",
        f"- AGC: α = {ac['alpha']}, δ = {ac['delta']} (조건 5개에 δ 0.05를 나눔), grid {ac['grid_step']}",
        f"- head: MLP (은닉 {cfg['heads']['hidden']} × 2층), seed {cfg['heads']['seeds']}. "
        "B1~B4의 수치는 seed별 결과의 평균 ± 표준편차",
        "",
        "## test 결과",
        "| 조건 | 학습 목표, 입력 | Stopping Accuracy | Mean Earliness | Harmful Gap | 최대 누적 조건부 Harmful Gap |",
        "|---|---|---|---|---|---|",
        f"| Fixed 0.9 | (참고) | {r['fixed_0.9']['stopping_accuracy']:.2%} | {r['fixed_0.9']['mean_earliness']:.2%} | "
        f"{r['fixed_0.9']['harmful_gap']:.2%} | {r['fixed_0.9']['max_accumulated_harmful_gap']:.2%} |",
        f"| B0 | {r['labels']['B0']} | {b0['test']['stopping_accuracy']:.2%} | {b0['test']['mean_earliness']:.2%} | "
        f"{b0['test']['harmful_gap']:.2%} | {b0['test']['max_accumulated_harmful_gap']:.2%} |",
    ]
    for cond in CONDITIONS:
        tests = [run["test"] for run in r["conditions"][cond]["runs"]]
        lines.append(f"| {cond} | {r['labels'][cond]} | "
                     + " | ".join(mean_std([t[key] for t in tests]) for key in
                                  ("stopping_accuracy", "mean_earliness", "harmful_gap", "max_accumulated_harmful_gap"))
                     + " |")
    lines += ["", "## B0 대비 차이 (같은 test 스케치로 paired bootstrap, 95% 구간, 첫 번째 seed)",
              "| 조건 | Stopping Accuracy 차이 | Mean Earliness 차이 |", "|---|---|---|"]
    for cond in CONDITIONS:
        d = r["conditions"][cond]["runs"][0]["vs_B0"]
        lines.append(f"| {cond} | {d['accuracy_diff']:+.2%} [{d['accuracy_ci95'][0]:+.2%}, {d['accuracy_ci95'][1]:+.2%}] | "
                     f"{d['earliness_diff']:+.2%} [{d['earliness_ci95'][0]:+.2%}, {d['earliness_ci95'][1]:+.2%}] |")
    lines += ["", "## 점수가 두 목표를 얼마나 잘 가르는가 (test, 10~90% 시점, AUROC)",
              "| 조건 | 지금 예측이 정답인지 | 멈춰도 손해가 없는지 |", "|---|---|---|",
              f"| B0 | {b0['auroc_correctness']:.4f} | {b0['auroc_not_harmful']:.4f} |"]
    for cond in CONDITIONS:
        runs = r["conditions"][cond]["runs"]
        lines.append(f"| {cond} | {np.mean([x['auroc_correctness'] for x in runs]):.4f} | "
                     f"{np.mean([x['auroc_not_harmful'] for x in runs]):.4f} |")
    lines += ["", "## AGC가 고른 시점별 threshold (B1~B4는 첫 번째 seed)",
              "| 조건 | " + " | ".join(f"{f:.0%}" for f in cfg["fractions"]) + " |",
              "|---|" + "---|" * len(cfg["fractions"]),
              f"| B0 | {fmt_thr(b0['thresholds'])} |"]
    for cond in CONDITIONS:
        lines.append(f"| {cond} | {fmt_thr(r['conditions'][cond]['runs'][0]['thresholds'])} |")
    if r.get("reference_b0"):
        ref = r["reference_b0"]
        lines += ["", f"참고: B0를 δ = {ref['delta']}로 보정하면 Stopping Accuracy {ref['test']['stopping_accuracy']:.3%}, "
                  f"Mean Earliness {ref['test']['mean_earliness']:.3%} (기존 Baseline + AGC 결과와 대조용)"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="정지 점수 학습 목표 비교 (B0~B4)")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(cfg["out_dir"]).expanduser() / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    result = run(cfg)
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    markdown = to_markdown(result)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
