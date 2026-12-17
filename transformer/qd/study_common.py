"""Persistence and provenance shared by the independently calibrated study."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def subset(split, indices):
    from qd.data import SketchSplit
    index = torch.as_tensor(indices, dtype=torch.long, device=split.points.device)
    return SketchSplit(split.points[index], split.lengths[index], split.labels[index], split.scale)


def validation_partitions(n, selection, screening, calibration, seed):
    if min(selection, screening, calibration) < 1 or selection + screening + calibration != n:
        raise ValueError("The three independent validation partitions must exhaust valid exactly")
    order = np.random.default_rng(seed).permutation(n)
    return {"model_selection": np.sort(order[:selection]),
            "screening": np.sort(order[selection:selection + screening]),
            "calibration": np.sort(order[selection + screening:])}


def progress(out, stage, **fields):
    atomic_json(Path(out) / "progress.json", {"stage": stage, "updated_utc": utc_now(), **fields})


def configure_torch():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_frozen_model(path, device):
    from qd.model import build_model
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["config"]["model"], len(checkpoint["classes"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval().requires_grad_(False)
    return model, checkpoint
