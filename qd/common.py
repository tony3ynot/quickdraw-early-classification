"""Shared utilities: config loading, seeding, logging."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str) -> dict:
    """Read a YAML config file and expand paths containing `~` to absolute paths."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section, key in (("data", "raw_dir"), ("data", "cache_dir"), ("train", "out_dir")):
        cfg[section][key] = str(Path(cfg[section][key]).expanduser())
    return cfg


def run_dir(cfg: dict) -> Path:
    """Directory where this experiment's checkpoints, logs and results are saved."""
    return Path(cfg["train"]["out_dir"]) / cfg["run_name"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Logger:
    """Print to the screen and also append the same text to a file."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
