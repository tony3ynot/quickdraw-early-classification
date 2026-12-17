"""2-layer Mamba sketch classifier.

The Mamba implementation is the official mamba-ssm package.
  Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
  https://arxiv.org/abs/2312.00752 / https://github.com/state-spaces/mamba

Key property: Mamba blocks are causal (unidirectional), so the output at position t
only sees points up to t. The prediction after observing the first m points is
therefore the output at position m-1, and early prediction never uses future
points. (Checked in tests/test_causality.py.)
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Mamba.step() uses a triton kernel by default. That kernel needs C compilation on first
# run, so it fails where the Python development headers (python3-dev) are missing. Setting it
# to None makes mamba-ssm use an equivalent pure-PyTorch path. forward(), used for training
# and ordinary inference, is not affected.


class MambaBlock(nn.Module):
    """Pre-norm residual block: x + Mamba(LayerNorm(x))."""

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        import mamba_ssm.modules.mamba_simple as _mamba_simple
        from mamba_ssm import Mamba
        _mamba_simple.selective_state_update = None
        self.norm = nn.LayerNorm(d_model)
        self.mixer = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mixer(self.norm(x))


class MambaClassifier(nn.Module):
    """Point sequence [B, L, 3] -> class logits at every step [B, L, C]."""

    def __init__(self, n_classes: int, d_in: int = 3, d_model: int = 256, n_layers: int = 2,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)  # one point (Δx, Δy, pen_lift) -> embedding
        self.blocks = nn.ModuleList(
            MambaBlock(d_model, d_state, d_conv, expand) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """With last_only=True, compute only the last-position logits [B, C] (for inference)."""
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        if last_only:
            h = h[:, -1]
        return self.head(self.norm(h))

    # ---- Streaming inference: keep state and process only newly arrived points ----
    # Gives the same result as recomputing the prefix from scratch with forward()
    # (tests/test_causality.py), but does not recompute points already seen. Uses
    # mamba-ssm's step() API directly.

    def init_stream_state(self, batch_size: int = 1) -> list:
        """Empty state at the start of a sketch: one (conv state, SSM state) pair per block."""
        return [block.mixer.allocate_inference_cache(batch_size, max_seqlen=None)
                for block in self.blocks]

    def step(self, point: torch.Tensor, state: list) -> torch.Tensor:
        """Process one point [B, 3]. Updates state in place and returns the feature [B, d_model] at this step."""
        h = self.embed(point).unsqueeze(1)  # [B, 1, d_model]
        for block, (conv_state, ssm_state) in zip(self.blocks, state):
            out, _, _ = block.mixer.step(block.norm(h), conv_state, ssm_state)
            h = h + out
        return h.squeeze(1)

    def classify(self, feature: torch.Tensor) -> torch.Tensor:
        """Feature returned by step() -> class logits [B, C]."""
        return self.head(self.norm(feature))


def build_model(model_cfg: dict, n_classes: int) -> nn.Module:
    options = dict(model_cfg)
    model_type = options.pop("type", "mamba")
    if model_type == "transformer":
        from qd.models.transformer import TransformerClassifier
        return TransformerClassifier(n_classes=n_classes, **options)
    if model_type == "mamba":
        return MambaClassifier(n_classes=n_classes, **options)
    raise ValueError(f"unknown model type: {model_type}")
