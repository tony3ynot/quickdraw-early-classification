"""Pure NumPy/config contracts shared by GRU export, fitting and diagnostics."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from qd_exp.cache import file_sha256, save_json_atomic

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS = np.arange(1, 11, dtype=np.float64) / 10
COUNTS = {"train": 1_400_000, "valid": 50_000, "test": 50_000}
CLASSES = "cat dog rabbit elephant fish car bus bicycle airplane train chair table clock cup umbrella tree flower mushroom cloud mountain".split()
PARTITION_COUNTS = {"model_selection": 10_000, "screening": 20_000, "calibration": 20_000}
PARTITION_SHA256 = "2d9d4622878f7a05317cdb8a36df64a57aa1cbe97cb9df9f2c7a102db5e7e271"


def path(value):
    return Path(value).expanduser().resolve()


def load_config(filename):
    filename = path(filename)
    cfg = yaml.safe_load(filename.read_text(encoding="utf-8"))
    cfg["out_dir"] = str(path(cfg["out_dir"]))
    cfg["partitions"] = str(path(cfg["partitions"]))
    for spec in cfg["traces"].values():
        spec["path"] = str(path(spec["path"]))
    if "adapter" in cfg:
        for key in ("checkpoint", "backbone_config"):
            cfg["adapter"][key] = str(path(cfg["adapter"][key]))
    if not np.array_equal(np.asarray(cfg["fractions"]), FRACTIONS):
        raise ValueError("Observation fractions must remain the shared 10% through 100%")
    return cfg


def load_backbone_config(cfg):
    filename = path(cfg["adapter"]["backbone_config"])
    b = yaml.safe_load(filename.read_text(encoding="utf-8"))
    for section, key in (("data", "raw_dir"), ("data", "cache_dir"), ("train", "out_dir")):
        b[section][key] = str(path(b[section][key]))
    if b["data"]["classes"] != CLASSES or b["data"].get("validate_official_counts") is not True:
        raise ValueError("Original class order and official count checks must remain enabled")
    return b


def verify_upstream():
    provenance = json.loads((ROOT / "source_provenance.json").read_text())
    for name, expected in provenance["upstream_files_unchanged"].items():
        if file_sha256(ROOT / name) != expected:
            raise ValueError(f"Shared upstream file changed: {name}")
    return provenance


def partitions(filename, check_hash=True):
    filename = path(filename)
    if check_hash and file_sha256(filename) != PARTITION_SHA256:
        raise ValueError("Use the exact shared validation_partitions.npz from the uploaded study")
    with np.load(filename, allow_pickle=False) as z:
        if set(z.files) != set(PARTITION_COUNTS):
            raise ValueError("Unexpected validation partition roles")
        parts = {k: np.asarray(z[k], dtype=np.int64) for k in PARTITION_COUNTS}
    for key, count in PARTITION_COUNTS.items():
        if parts[key].shape != (count,) or len(np.unique(parts[key])) != count:
            raise ValueError("Invalid validation partition size or duplicates")
    if not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(COUNTS["valid"])):
        raise ValueError("Validation roles must be disjoint and cover exactly 50,000 source indices")
    return parts


def smoke_config(cfg):
    """Separate directories and reduced budget, never used as formal results."""
    out = copy.deepcopy(cfg)
    model = cfg["adapter"]["model_label"]
    smoke_root = path(cfg["out_dir"]) / "smoke"
    out["name"] = f"gru_{model}_smoke"
    out["out_dir"] = str(smoke_root)
    out["traces"] = {s: {"format": "npy_dir", "path": str(smoke_root / "predictions" / model / s)}
                     for s in COUNTS}
    out["heads"].update({"hidden": 16, "epochs": 1, "batch_size": 64,
                         "eval_every": 10, "seeds": [0]})
    out["bootstrap"]["repeats"] = 20
    out["smoke_only"] = True
    out["adapter"]["smoke_only"] = True
    return out


def selected_indices(split, smoke, parts):
    if not smoke:
        return np.arange(COUNTS[split], dtype=np.int64)
    if split == "valid":
        return np.sort(np.concatenate([v[np.linspace(0, len(v)-1, 200, dtype=np.int64)]
                                       for v in parts.values()]))
    return np.unique(np.linspace(0, COUNTS[split] - 1, 256 if split == "train" else 64, dtype=np.int64))


def prefix_counts(lengths):
    lengths = np.asarray(lengths, dtype=np.int64)
    return np.minimum(np.maximum(np.ceil(lengths[:, None] * FRACTIONS - 1e-9).astype(np.int64), 1), lengths[:, None])


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prediction_costs(stops, n_obs, n_features=0, hidden=128):
    stops = np.asarray(stops, dtype=np.int64)
    n_obs = np.asarray(n_obs, dtype=np.int64)
    new = np.ones_like(n_obs, dtype=bool)
    new[:, 1:] = np.diff(n_obs, axis=1) != 0
    visited = np.arange(n_obs.shape[1])[None, :] <= stops[:, None]
    readouts = (new & visited).sum(1)
    recompute_points = (n_obs * new * visited).sum(1)
    stream_points = n_obs[np.arange(len(stops)), stops]
    head_calls = stops + 1 if n_features else np.zeros(len(stops), dtype=np.int64)
    score_mac = n_features * hidden + hidden * hidden + hidden if n_features else 0
    return {"recompute_points": recompute_points, "stream_points": stream_points,
            "classifier_readouts": readouts, "score_calls": head_calls,
            "recompute_model_macs": 787_200 * recompute_points + 5_120 * readouts,
            "stream_model_macs": 787_200 * stream_points + 5_120 * readouts,
            "score_head_macs": score_mac * head_calls}
