"""Analytic count of the inference cost (FLOPs) of the Mamba classifier.

Tools such as fvcore/thop cannot count Mamba's selective scan (a custom CUDA op), so their numbers come out too small.
So we count by hand, using the same conventions as fvcore.
  - one multiply-add = 1 FLOP (Linear: in*out, Conv1d: (in/groups)*kernel*out)
  - activations, normalization and elementwise ops such as exp/softplus are not counted.
  - the selective scan is counted as 4 multiplies per token, per channel, per state:
      Δ·A in exp(Δ·A), Δ·B·x, the state update h = Ā·h + B̄x, and the output y += C·h
    plus 2 per channel for the D·x skip and the gate product (y·silu(z)).

Every layer does the same computation for each token (point), so FLOPs are exactly proportional to the number of observed points.
"""
from __future__ import annotations

import torch.nn as nn
from mamba_ssm import Mamba


def flops_per_token(model: nn.Module) -> int:
    """FLOPs to process one point (excluding the classification head)."""
    total = 0
    for module in model.modules():
        if module is model.head or module is getattr(model, "stop_head", None):
            continue  # the output head is computed only when a prediction is read, not for every point
        if isinstance(module, nn.Linear):
            total += module.in_features * module.out_features
        elif isinstance(module, nn.Conv1d):
            total += (module.in_channels // module.groups) * module.kernel_size[0] * module.out_channels
        elif isinstance(module, Mamba):
            total += 4 * module.d_inner * module.d_state + 2 * module.d_inner
    return total


def head_flops(model: nn.Module) -> int:
    """Cost of reading one prediction: the classification head (+ the stop head if present). Applied only at the last position during inference."""
    total = model.head.in_features * model.head.out_features
    stop_head = getattr(model, "stop_head", None)
    if stop_head is not None:
        total += stop_head.in_features * stop_head.out_features
    return total


def forward_flops(model: nn.Module, n_points: int) -> int:
    """FLOPs of one inference from scratch on a prefix of n_points points."""
    return n_points * flops_per_token(model) + head_flops(model)
