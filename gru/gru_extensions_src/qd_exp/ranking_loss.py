"""Past-maximum discriminative-margin ranking loss, adapted to sketches.

Reference: Ma, Sigal, Sclaroff, CVPR 2016, equations 11--14 and section 4.3.
https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Ma_Learning_Activity_Progression_CVPR_2016_paper.pdf

The paper explicitly omits gradients with respect to past softmax outputs.
Consequently the historical maximum is detached, while normal GRU BPTT is
unchanged. One QuickDraw sketch has one label throughout, with no activity
transition. All losses are summed over valid points and divided by their
count, matching the existing GRU baseline. The first point has zero ranking
penalty. PyTorch is imported lazily so the NumPy references run without it.
"""
from __future__ import annotations

import math

import numpy as np


LOSS_CONVENTION = {
    "name": "past_max_discriminative_margin_ranking",
    "paper": "Ma et al., CVPR 2016, equations 11-14, section 4.3",
    "margin": "softmax_true_minus_max_softmax_other",
    "historical_target": "maximum_over_strictly_previous_points_detached",
    "aggregation": "sum_valid_point_penalties_divided_by_all_valid_points",
    "first_point_penalty": 0,
    "padding": "excluded",
    "gru_bptt": "unchanged",
}


def _checked_numpy_margins(margins, lengths):
    margins = np.asarray(margins, dtype=np.float64)
    lengths = np.asarray(lengths)
    if margins.ndim != 2 or min(margins.shape) < 1:
        raise ValueError("margins must have nonempty shape [batch, points]")
    if lengths.shape != (margins.shape[0],) or not np.issubdtype(lengths.dtype, np.integer):
        raise ValueError("lengths must be an integer vector with one entry per sketch")
    if np.any(lengths < 1) or np.any(lengths > margins.shape[1]):
        raise ValueError("Sketch lengths must be in [1, points]")
    valid = np.arange(margins.shape[1])[None, :] < lengths[:, None]
    if not np.isfinite(margins[valid]).all():
        raise ValueError("Valid margins must be finite")
    return margins, lengths.astype(np.int64, copy=False)


def ranking_penalty_from_margins_numpy(margins, lengths) -> float:
    """Independent loop reference; padded positions never enter the sum."""
    margins, lengths = _checked_numpy_margins(margins, lengths)
    total = 0.0
    for row, length in zip(margins, lengths):
        previous_best = float(row[0])
        for t in range(1, int(length)):
            total += max(0.0, previous_best - float(row[t]))
            previous_best = max(previous_best, float(row[t]))
    return total / int(lengths.sum())


def margin_ranking_loss_numpy(logits, lengths, labels) -> float:
    """Stable-softmax reference for checking the PyTorch objective."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    if logits.ndim != 3 or logits.shape[-1] < 2:
        raise ValueError("logits must have shape [batch, points, classes>=2]")
    if labels.shape != (logits.shape[0],) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be an integer class vector")
    if np.any(labels < 0) or np.any(labels >= logits.shape[-1]):
        raise ValueError("Class label outside the logits range")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    target = np.take_along_axis(probabilities, labels[:, None, None], axis=-1).squeeze(-1)
    other = probabilities.copy()
    for b, label in enumerate(labels):
        other[b, :, int(label)] = -np.inf
    margins = target - other.max(axis=-1)
    return ranking_penalty_from_margins_numpy(margins, lengths)


def dense_cross_entropy(logits, lengths, labels, reduction: str = "mean"):
    """Same uniform-valid-point CE and public signature as the GRU baseline."""
    import torch
    import torch.nn.functional as F

    batch, points, _ = logits.shape
    valid = torch.arange(points, device=logits.device)[None, :] < lengths[:, None]
    targets = labels[:, None].expand(batch, points)
    return F.cross_entropy(logits[valid].float(), targets[valid], reduction=reduction)


def ranking_penalty_from_margins(margins, lengths):
    """Differentiable penalty with a strictly past, stop-gradient target.

    This detaches historical *readout values*, not recurrent hidden states.
    Padding cannot affect a preceding valid point in a causal sequence.
    """
    import torch

    if margins.ndim != 2 or min(margins.shape) < 1:
        raise ValueError("margins must have nonempty shape [batch, points]")
    if lengths.ndim != 1 or lengths.shape[0] != margins.shape[0]:
        raise ValueError("lengths must have one entry per sketch")
    if margins.shape[1] == 1:
        return margins.sum() * 0.0
    historical = margins.detach().cummax(dim=1).values[:, :-1]
    current = margins[:, 1:]
    penalty = torch.relu(historical - current)
    valid = torch.arange(1, margins.shape[1], device=margins.device)[None, :] < lengths[:, None]
    # masked_select, rather than multiplication, also excludes nonfinite
    # diagnostic padding values without creating 0*NaN contributions.
    return penalty.masked_select(valid).sum() / lengths.sum()


def margin_ranking_loss(logits, lengths, labels):
    """Softmax-margin formulation; always compute probabilities in FP32."""
    import torch
    import torch.nn.functional as F

    if logits.ndim != 3 or logits.shape[-1] < 2:
        raise ValueError("logits must have shape [batch, points, classes>=2]")
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        raise ValueError("labels must have one class index per sketch")
    probabilities = logits.float().softmax(dim=-1)
    targets = labels[:, None, None].expand(-1, logits.shape[1], 1)
    positive = probabilities.gather(-1, targets).squeeze(-1)
    target_mask = F.one_hot(labels, num_classes=logits.shape[-1]).bool()[:, None, :]
    negative = probabilities.masked_fill(target_mask, float("-inf")).amax(dim=-1)
    return ranking_penalty_from_margins(positive - negative, lengths)


def loss_components(logits, lengths, labels, ranking_lambda: float = 6.0) -> dict:
    """Return total, CE and unweighted ranking tensors for logging/training."""
    ranking_lambda = float(ranking_lambda)
    if not math.isfinite(ranking_lambda) or ranking_lambda < 0:
        raise ValueError("ranking_lambda must be finite and nonnegative")
    ce = dense_cross_entropy(logits, lengths, labels)
    if ranking_lambda == 0.0:
        # Exact control branch: no softmax/ranking graph or extra gradient.
        return {"loss": ce, "dense_ce": ce, "ranking_loss": ce.detach().new_zeros(())}
    ranking = margin_ranking_loss(logits, lengths, labels)
    return {"loss": ce + ranking_lambda * ranking, "dense_ce": ce, "ranking_loss": ranking}
