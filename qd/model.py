"""2-layer Mamba sketch classifier.

Mamba is implemented with the official mamba-ssm package.
  Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
  https://arxiv.org/abs/2312.00752 / https://github.com/state-spaces/mamba

Key property: Mamba blocks are causal (unidirectional), so the output at position t sees only points up to t.
Hence "the prediction after observing only the first m points" equals the output at position m-1,
and early prediction uses no information from future points. (Verified in tests/test_causality.py)
"""
from __future__ import annotations

import mamba_ssm.modules.mamba_simple as _mamba_simple
import torch
import torch.nn as nn
from mamba_ssm import Mamba

# Mamba.step() uses a triton kernel by default, and this kernel needs C compilation on its first run,
# so it fails in environments without Python development headers (python3-dev). Setting it to None makes mamba-ssm
# use a pure PyTorch path that does the same computation. forward(), used for training and ordinary inference, is unaffected.
_mamba_simple.selective_state_update = None


class MambaBlock(nn.Module):
    """Pre-norm residual block: x + Mamba(LayerNorm(x))."""

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mixer(self.norm(x))


class MambaClassifier(nn.Module):
    """Point sequence [B, L, 3] → class logits at every step [B, L, C]."""

    def __init__(self, n_classes: int, d_in: int = 3, d_model: int = 256, n_layers: int = 2,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2, stop_head: bool = False):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)  # one point (Δx, Δy, pen_lift) → embedding
        self.blocks = nn.ModuleList(
            MambaBlock(d_model, d_state, d_conv, expand) for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        # For ELECTS: a second output giving the logit of "probability of stopping now" (absent in the baseline)
        self.stop_head = nn.Linear(d_model, 1) if stop_head else None

    def encode(self, x: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """Point sequence → hidden state at every step [B, L, d_model] (last position only [B, d_model] if last_only)."""
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return h[:, -1] if last_only else h

    def readout(self, hidden: torch.Tensor):
        """Hidden state → (normalized feature, class logits, stop logit or None).

        The feature and logits are used as inputs to the stopping policies (qd/policies.py).
        """
        feature = self.norm(hidden)
        stop_logit = self.stop_head(feature).squeeze(-1) if self.stop_head is not None else None
        return feature, self.head(feature), stop_logit

    def forward(self, x: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """With last_only=True, compute only the logits at the last position [B, C] (for inference)."""
        return self.readout(self.encode(x, last_only))[1]

    # ---- Streaming inference: keep the state and process only newly arrived points ----
    # Gives the same result as recomputing the prefix from scratch with forward() (tests/test_causality.py),
    # but does not recompute points already seen. Uses the mamba-ssm step() API as is.

    def init_stream_state(self, batch_size: int = 1) -> list:
        """Empty state at the start of a sketch. One (conv state, SSM state) pair per block."""
        return [block.mixer.allocate_inference_cache(batch_size, max_seqlen=None)
                for block in self.blocks]

    def step(self, point: torch.Tensor, state: list) -> torch.Tensor:
        """Process one point [B, 3]. state is updated in place; returns the hidden state at this step [B, d_model]."""
        h = self.embed(point).unsqueeze(1)  # [B, 1, d_model]
        for block, (conv_state, ssm_state) in zip(self.blocks, state):
            out, _, _ = block.mixer.step(block.norm(h), conv_state, ssm_state)
            h = h + out
        return h.squeeze(1)

    def classify(self, hidden: torch.Tensor) -> torch.Tensor:
        """Hidden state returned by step() or encode() → class logits [B, C]."""
        return self.readout(hidden)[1]


def build_model(model_cfg: dict, n_classes: int) -> MambaClassifier:
    return MambaClassifier(n_classes=n_classes, **model_cfg)
