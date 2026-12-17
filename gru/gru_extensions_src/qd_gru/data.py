"""QuickDraw data: download, preprocessed cache, batching.

Source: the official Sketch-RNN QuickDraw dataset
  https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset
Each class has one `<class>.npz` file that already contains the official split
(train 70,000 / valid 2,500 / test 2,500). No new split is made here.

A sketch is an int16 array of shape [n_points, 3] in stroke-3 format.
  (Δx, Δy, pen_lift): offset from the previous point, and 1 if the pen is lifted at this point

Run (from the repo root on the VM):
  python -m qd_gru.data --config configs/gru_20cls.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch

from qd_gru.common import load_config

RAW_URL = "https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{name}.npz"
SPLITS = ("train", "valid", "test")


# --------------------------------------------------------------------------- #
# 1. Download and preprocessed cache
# --------------------------------------------------------------------------- #
def download_raw(classes: Sequence[str], raw_dir: Path) -> None:
    """Download only the missing class files from the official bucket."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in classes:
        path = raw_dir / f"{name}.npz"
        if path.exists():
            continue
        url = RAW_URL.format(name=urllib.parse.quote(name))
        print(f"downloading {url}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)


def cache_dir_for(data_cfg: dict) -> Path:
    """Name the cache so that the same class list and max_len reuse the same cache."""
    classes = data_cfg["classes"]
    digest = hashlib.sha1(",".join(classes).encode()).hexdigest()[:8]
    return Path(data_cfg["cache_dir"]) / f"{len(classes)}cls_len{data_cfg['max_len']}_{digest}"


def _pack(groups: list, max_len: int):
    """Pack variable-length sketches into one zero-padded [N, T, 3] array."""
    n_total = sum(len(sketches) for sketches, _ in groups)
    longest = max(len(s) for sketches, _ in groups for s in sketches)
    pad_len = min(max_len, longest)
    points = np.zeros((n_total, pad_len, 3), dtype=np.int16)
    lengths = np.zeros(n_total, dtype=np.int16)
    labels = np.zeros(n_total, dtype=np.int16)
    n_truncated = 0
    i = 0
    for sketches, label in groups:
        for sketch in sketches:
            n = min(len(sketch), pad_len)
            n_truncated += len(sketch) > pad_len
            points[i, :n] = sketch[:n]
            lengths[i] = n
            labels[i] = label
            i += 1
    return points, lengths, labels, int(n_truncated)


def build_cache(data_cfg: dict) -> Path:
    """Raw .npz -> array cache ready for training. Reuses the cache if it already exists."""
    out = cache_dir_for(data_cfg)
    if (out / "meta.json").exists():
        validate_cache(out, data_cfg)
        return out

    classes = list(data_cfg["classes"])
    raw_dir = Path(data_cfg["raw_dir"])
    max_len = int(data_cfg["max_len"])
    download_raw(classes, raw_dir)
    out.mkdir(parents=True, exist_ok=True)

    groups = {split: [] for split in SPLITS}  # split -> [(sketch arrays, label)]
    counts, length_stats = {}, {}
    for label, name in enumerate(classes):
        with np.load(raw_dir / f"{name}.npz", encoding="latin1", allow_pickle=True) as raw:
            counts[name] = {}
            for split in SPLITS:
                sketches = raw[split]
                groups[split].append((sketches, label))
                counts[name][split] = len(sketches)
                if split == "train":
                    n_points = np.array([len(s) for s in sketches])
                    length_stats[name] = {
                        "min": int(n_points.min()),
                        "mean": round(float(n_points.mean()), 1),
                        "max": int(n_points.max()),
                    }

    meta = {
        "classes": classes,
        "max_len": max_len,
        "counts": counts,
        "train_points_per_sketch": length_stats,
        "truncated": {},
        "pad_len": {},
    }
    for split in SPLITS:
        points, lengths, labels, n_truncated = _pack(groups[split], max_len)
        np.save(out / f"{split}_points.npy", points)
        np.save(out / f"{split}_lengths.npy", lengths)
        np.save(out / f"{split}_labels.npy", labels)
        meta["truncated"][split] = n_truncated
        meta["pad_len"][split] = int(points.shape[1])
        if split == "train":
            # Coordinate normalization constant: std of all (Δx, Δy) in train (as in Sketch-RNN).
            # It is a single dataset-wide constant, so it uses no future points of any individual sketch.
            valid_mask = np.arange(points.shape[1])[None, :] < lengths[:, None]
            meta["scale"] = float(points[..., :2][valid_mask].std(dtype=np.float64))

    # meta.json is written last, so its presence means the cache is complete.
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    validate_cache(out, data_cfg)
    return out


def validate_cache(cache_dir: Path, data_cfg: dict) -> None:
    """Check cache identity/counts without changing the shared Mamba cache.

    Small synthetic fixtures can set validate_official_counts=False. The
    delivered experiment config keeps this True for the official benchmark.
    """
    meta = load_meta(cache_dir)
    if meta["classes"] != list(data_cfg["classes"]) or meta["max_len"] != int(data_cfg["max_len"]):
        raise ValueError("Cache class order/max_len does not match this config")
    scale = float(meta["scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cache has an invalid train normalization scale")
    expected = {"train": 70000, "valid": 2500, "test": 2500}
    for split in SPLITS:
        counts = [int(meta["counts"][c][split]) for c in meta["classes"]]
        if data_cfg.get("validate_official_counts", True) and any(n != expected[split] for n in counts):
            raise ValueError(f"{split}: expected {expected[split]} samples per class, found {counts}")
        arrays = [np.load(cache_dir / f"{split}_{key}.npy", mmap_mode="r")
                  for key in ("points", "lengths", "labels")]
        points, lengths, labels = arrays
        n = sum(counts)
        if (points.ndim != 3 or points.shape[0] != n or points.shape[2] != 3
                or lengths.shape != (n,) or labels.shape != (n,)):
            raise ValueError(f"{split}: cache array shapes disagree with metadata")
        if not len(lengths) or lengths.min() < 1 or lengths.max() > points.shape[1]:
            raise ValueError(f"{split}: empty or invalid sketch lengths")
        if points.shape[1] > int(data_cfg["max_len"]):
            raise ValueError(f"{split}: cache exceeds max_len")
        if not np.array_equal(np.bincount(labels.astype(np.int64), minlength=len(counts)), counts):
            raise ValueError(f"{split}: cached class counts disagree with metadata")


def load_meta(cache_dir: Path) -> dict:
    with open(cache_dir / "meta.json", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# 2. Data splits held in (GPU) memory
# --------------------------------------------------------------------------- #
@dataclass
class SketchSplit:
    """One whole split (train/valid/test). The tensors live entirely on the GPU and batches are made by indexing.

    The data is small (1.4M train sketches ≈ 1.5GB), so this is fast enough without DataLoader workers.
    """

    points: torch.Tensor   # int16 [N, T, 3], zero-padded at the end
    lengths: torch.Tensor  # int64 [N], actual number of points per sketch
    labels: torch.Tensor   # int64 [N]
    scale: float           # normalization constant that (Δx, Δy) are divided by

    def __len__(self) -> int:
        return self.points.shape[0]

    def to(self, device) -> "SketchSplit":
        return SketchSplit(self.points.to(device), self.lengths.to(device),
                           self.labels.to(device), self.scale)

    def batch(self, idx: torch.Tensor):
        """Indices -> (model input x [B, L, 3] float, lengths [B], labels [B]).

        L is the length of the longest sketch in the batch. Padding is always at the end,
        so in a causal model it does not affect the outputs at real point positions.
        """
        lengths = self.lengths[idx]
        x = self.points[idx, : int(lengths.max())].float()
        x[..., :2] /= self.scale
        return x, lengths, self.labels[idx]

    def batches(self, batch_size: int, shuffle: bool = False,
                generator: torch.Generator | None = None,
                drop_last: bool = False) -> Iterator:
        n = len(self)
        if shuffle:
            order = torch.randperm(n, generator=generator).to(self.points.device)
        else:
            order = torch.arange(n, device=self.points.device)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            if drop_last and len(idx) < batch_size:
                break
            yield self.batch(idx)


def load_split(cache_dir: Path, split: str) -> SketchSplit:
    meta = load_meta(cache_dir)
    return SketchSplit(
        points=torch.from_numpy(np.load(cache_dir / f"{split}_points.npy")),
        lengths=torch.from_numpy(np.load(cache_dir / f"{split}_lengths.npy")).long(),
        labels=torch.from_numpy(np.load(cache_dir / f"{split}_labels.npy")).long(),
        scale=meta["scale"],
    )


# --------------------------------------------------------------------------- #
# 3. Observation fraction -> number of observed points
# --------------------------------------------------------------------------- #
def prefix_lengths(lengths: torch.Tensor, fractions: Sequence[float]) -> torch.Tensor:
    """Sketch lengths [N] -> number of points seen at each observation fraction [N, K].

    At fraction f of a sketch with n points, the first ceil(n * f) points (at least 1) are seen.
    This is the shared team evaluation definition, so every model must use this function.
    """
    f = torch.tensor(list(fractions), dtype=torch.float64, device=lengths.device)
    # 1e-9: prevents seeing one extra point due to floating-point error such as 40 * 0.1 = 4.000000001.
    k = torch.ceil(lengths.double().unsqueeze(1) * f - 1e-9).long()
    return torch.minimum(k.clamp(min=1), lengths.unsqueeze(1))


# --------------------------------------------------------------------------- #
# CLI: prepare data + print per-class counts
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="QuickDraw 데이터 다운로드 및 캐시 생성")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache = build_cache(cfg["data"])
    meta = load_meta(cache)

    print(f"cache: {cache}")
    print(f"정규화 상수(scale): {meta['scale']:.4f}   잘린 스케치 수: {meta['truncated']}")
    print(f"{'class':12s} {'train':>8s} {'valid':>7s} {'test':>7s}   점 개수(train) min/mean/max")
    totals = {split: 0 for split in SPLITS}
    for name in meta["classes"]:
        c, s = meta["counts"][name], meta["train_points_per_sketch"][name]
        for split in SPLITS:
            totals[split] += c[split]
        print(f"{name:12s} {c['train']:8d} {c['valid']:7d} {c['test']:7d}   "
              f"{s['min']} / {s['mean']} / {s['max']}")
    print(f"{'total':12s} {totals['train']:8d} {totals['valid']:7d} {totals['test']:7d}")


if __name__ == "__main__":
    main()
