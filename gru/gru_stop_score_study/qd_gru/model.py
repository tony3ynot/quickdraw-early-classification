"""Causal two-layer GRU point-sequence classifier (no Mamba dependency)."""
from __future__ import annotations

import torch
from torch import nn


def model_dimensions(config: dict) -> tuple[int, int, int, int, float]:
    """Return input/embed/hidden/layers/dropout, accepting the original n_layers key."""
    if "n_layers" in config and "num_layers" in config:
        if int(config["n_layers"]) != int(config["num_layers"]):
            raise ValueError("n_layers and num_layers disagree")
    d_in = int(config.get("d_in", 3))
    d_model = int(config.get("d_model", 256))
    hidden = int(config.get("hidden_size", d_model))
    layers = int(config.get("n_layers", config.get("num_layers", 2)))
    dropout = float(config.get("dropout", 0.0))
    if min(d_in, d_model, hidden, layers) <= 0:
        raise ValueError("Model dimensions must be positive")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1)")
    if config.get("bidirectional", False):
        raise ValueError("Early classification requires a unidirectional GRU")
    return d_in, d_model, hidden, layers, dropout


class GRUClassifier(nn.Module):
    """[B,T,3] -> [B,T,C], with explicit hidden-state reuse for online inference.

    A separate encode/classify API lets stream_token apply the classification head
    only at scheduled observation points, just like chunk and prefix evaluation.
    Right padding must be masked in the loss; output at a valid point never sees
    later points or right padding because the GRU is unidirectional.
    """

    def __init__(self, model_cfg: dict, num_classes: int):
        super().__init__()
        d_in, d_model, hidden, layers, dropout = model_dimensions(model_cfg)
        if num_classes < 2:
            raise ValueError("num_classes must be at least two")
        self.embed = nn.Linear(d_in, d_model)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=layers,
            bias=True,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=False,
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, num_classes)

    def initial_hidden(self, batch_size: int = 1, device=None, dtype=None) -> torch.Tensor:
        """Allocate state outside an inference timing interval when desired."""
        parameter = self.embed.weight
        return torch.zeros(
            self.gru.num_layers, batch_size, self.gru.hidden_size,
            device=parameter.device if device is None else device,
            dtype=parameter.dtype if dtype is None else dtype,
        )

    def encode(self, x: torch.Tensor, hidden: torch.Tensor | None = None):
        if x.ndim != 3 or x.shape[-1] != self.embed.in_features:
            raise ValueError("Input must have shape [batch, points, input_features]")
        if x.shape[1] == 0:
            raise ValueError("At least one new point is required")
        return self.gru(self.embed(x), hidden)

    def classify(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(features))

    def forward(self, x: torch.Tensor, last_only: bool = False,
                hidden: torch.Tensor | None = None, return_hidden: bool = False):
        features, next_hidden = self.encode(x, hidden)
        logits = self.classify(features[:, -1] if last_only else features)
        return (logits, next_hidden) if return_hidden else logits


def build_model(model_cfg: dict, n_classes: int) -> GRUClassifier:
    return GRUClassifier(model_cfg, n_classes)
