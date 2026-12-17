"""Analytic inference cost (FLOPs) of the Mamba classifier.

Tools such as fvcore/thop cannot count Mamba's selective scan (a custom CUDA op), so
they undercount. We count by hand, using the same convention as fvcore:
  - one multiply-add = 1 FLOP (Linear: in*out, Conv1d: (in/groups)*kernel*out)
  - activations, normalization, and elementwise ops such as exp/softplus are not counted.
  - the selective scan counts 4 multiplies per token, per channel, per state:
      Δ·A in exp(Δ·A), Δ·B·x, the state update h = Ā·h + B̄x, and the output y += C·h
    plus 2 per channel for the D·x skip and the gate product (y·silu(z)).

Every layer does the same work per token (point), so FLOPs are exactly proportional
to the number of observed points.
"""
from __future__ import annotations

import torch.nn as nn


def flops_per_token(model: nn.Module) -> int:
    """FLOPs to process one point (excluding the classification head)."""
    from qd.models.transformer import TransformerClassifier
    if isinstance(model, TransformerClassifier):
        raise ValueError("Transformer FLOPs depend on prefix length; use forward_flops")
    from mamba_ssm import Mamba
    total = 0
    for module in model.modules():
        if module is model.head:
            continue
        if isinstance(module, nn.Linear):
            total += module.in_features * module.out_features
        elif isinstance(module, nn.Conv1d):
            total += (module.in_channels // module.groups) * module.kernel_size[0] * module.out_channels
        elif isinstance(module, Mamba):
            total += 4 * module.d_inner * module.d_state + 2 * module.d_inner
    return total


def head_flops(model: nn.Module) -> int:
    """One application of the classification head (applied only at the last position during inference)."""
    return model.head.in_features * model.head.out_features


def forward_flops(model: nn.Module, n_points: int) -> int:
    """FLOPs for one from-scratch inference over a prefix of n_points points."""
    from qd.models.transformer import TransformerClassifier
    if isinstance(model, TransformerClassifier):
        n = int(n_points)
        d = model.embed.out_features
        total = n * model.embed.in_features * d
        for block in model.blocks:
            ff = block.linear1.out_features
            # Q/K/V and output projections, dense QK^T and AV, and two FFN
            # projections. One multiply-add = one FLOP (the team's convention).
            # This counts dense masked attention, not a triangular idealization.
            total += 4 * n * d * d + 2 * n * n * d + 2 * n * d * ff
        return total + head_flops(model)
    return n_points * flops_per_token(model) + head_flops(model)


def cached_forward_flops(model: nn.Module, n_new: int, n_cached: int) -> int:
    """MAC=1 cost for one new chunk and one last-position classification.

    Dense rectangular attention: n_new queries by n_cached+n_new keys.
    Memory allocation, K/V writes, normalization and elementwise ops are
    excluded, consistently with forward_flops and the original experiment.
    """
    from qd.models.transformer import TransformerClassifier
    if not isinstance(model, TransformerClassifier):
        raise TypeError("cached_forward_flops requires TransformerClassifier")
    if n_new < 1 or n_cached < 0:
        raise ValueError("n_new must be positive and n_cached nonnegative")
    d = model.embed.out_features
    total = n_new * model.embed.in_features * d
    for block in model.blocks:
        ff = block.linear1.out_features
        total += (4 * n_new * d * d + 2 * n_new * (n_cached + n_new) * d
                  + 2 * n_new * d * ff)
    return total + head_flops(model)
