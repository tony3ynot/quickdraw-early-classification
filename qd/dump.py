"""Save a trained model's "outputs at each observation point" to a file.

Stopping policies (fixed threshold, Deep Optimal Stopping, AGC, etc.) can be trained and evaluated from
this file alone, without rerunning the classifier. For each sketch it stores, at 10 observation points (10%~100%),
  feature [K, d_model], class logits [K, C], and (if present) stop logit [K].
The model is causal, so it is enough to run inference once on the full sequence and pick out those positions.

Run (from the repo root on the VM):
  python -m qd.dump --config configs/mamba_20cls.yaml                       # valid, test
  python -m qd.dump --config configs/mamba_20cls.yaml --splits train --limit 200000
  python -m qd.dump --config configs/mamba_20cls.yaml --splits train --logits-only   # all of train, logits only

Output: ~/runs/<run_name>/obs_<split>.npz  (obs_<split>_logits.npz with --logits-only)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from qd.common import load_config, run_dir
from qd.data import SketchSplit, build_cache, load_meta, load_split, prefix_lengths
from qd.model import build_model


@dataclass
class Observations:
    """Per-observation-point outputs of one split. N = number of sketches, K = number of observation points."""

    feature: np.ndarray     # float16 [N, K, d_model]
    logits: np.ndarray      # float32 [N, K, C]
    stop_logit: np.ndarray  # float32 [N, K] (length 0 for a model without a stop head)
    labels: np.ndarray      # int64 [N]
    n_obs: np.ndarray       # int64 [N, K] number of points observed at each step
    fractions: np.ndarray   # float64 [K]

    @property
    def probs(self) -> np.ndarray:
        z = self.logits - self.logits.max(-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(-1, keepdims=True)

    def save(self, path: Path) -> None:
        np.savez(path, **self.__dict__)

    @staticmethod
    def load(path: Path) -> "Observations":
        with np.load(path) as f:
            return Observations(**{k: f[k] for k in f.files})

    def subset(self, idx: np.ndarray) -> "Observations":
        return Observations(self.feature[idx] if len(self.feature) else self.feature, self.logits[idx],
                            self.stop_logit[idx] if len(self.stop_logit) else self.stop_logit,
                            self.labels[idx], self.n_obs[idx], self.fractions)


@torch.inference_mode()
def collect(model, split: SketchSplit, fractions, batch_size: int,
            limit: int | None = None, seed: int = 0, logits_only: bool = False) -> Observations:
    model.eval()
    device = split.points.device
    order = torch.arange(len(split))
    if limit and limit < len(split):  # the cache is ordered by class, so sample at random
        order = torch.randperm(len(split), generator=torch.Generator().manual_seed(seed))[:limit].sort().values
    feats, logits_all, stops, labels_all, n_obs_all = [], [], [], [], []
    for start in range(0, len(order), batch_size):
        x, lengths, labels = split.batch(order[start:start + batch_size].to(device))
        feature, logits, stop_logit = model.readout(model.encode(x))   # [B, L, ...]
        n_obs = prefix_lengths(lengths, fractions)                     # [B, K]
        pos = n_obs - 1
        if not logits_only:  # features are large (10 × d_model per sketch), so they can be skipped for the full train split
            feats.append(feature.gather(1, pos.unsqueeze(-1).expand(-1, -1, feature.shape[-1])).half().cpu())
        logits_all.append(logits.gather(1, pos.unsqueeze(-1).expand(-1, -1, logits.shape[-1])).float().cpu())
        if stop_logit is not None:
            stops.append(stop_logit.gather(1, pos).float().cpu())
        labels_all.append(labels.cpu())
        n_obs_all.append(n_obs.cpu())
    return Observations(
        feature=torch.cat(feats).numpy() if feats else np.zeros(0, dtype=np.float16),
        logits=torch.cat(logits_all).numpy(),
        stop_logit=torch.cat(stops).numpy() if stops else np.zeros(0, dtype=np.float32),
        labels=torch.cat(labels_all).numpy(),
        n_obs=torch.cat(n_obs_all).numpy(),
        fractions=np.asarray(fractions, dtype=np.float64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="관찰 시점별 모델 출력 저장")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--checkpoint", default=None, help="기본값: ~/runs/<run_name>/best.pt")
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--limit", type=int, default=None, help="분할에서 무작위로 이 개수만 저장")
    parser.add_argument("--logits-only", action="store_true", help="feature 없이 logits만 저장 (파일 이름에 _logits)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    out = run_dir(cfg)
    device = torch.device("cuda")
    ckpt = torch.load(args.checkpoint or out / "best.pt", map_location="cpu", weights_only=True)
    cache = build_cache(ckpt["config"]["data"])
    model = build_model(ckpt["config"]["model"], n_classes=len(load_meta(cache)["classes"])).to(device)
    model.load_state_dict(ckpt["model"])

    for name in args.splits:
        split = load_split(cache, name).to(device)
        obs = collect(model, split, cfg["eval"]["fractions"], cfg["train"]["eval_batch_size"],
                      limit=args.limit, seed=cfg["seed"], logits_only=args.logits_only)
        path = out / (f"obs_{name}_logits.npz" if args.logits_only else f"obs_{name}.npz")
        obs.save(path)
        acc = (obs.logits.argmax(-1) == obs.labels[:, None]).mean(0)
        print(f"{name}: {len(obs.labels):,}개 저장 → {path}")
        print("  관찰 비율별 정확도: " + "  ".join(f"{a:.3f}" for a in acc))
        del split


if __name__ == "__main__":
    main()
