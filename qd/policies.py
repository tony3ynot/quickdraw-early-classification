"""Tools for evaluating stopping policies on the saved per-observation-point outputs (qd/dump.py).

A stopping policy is represented as an [N, K] bool matrix: for each sketch, "stop at this observation point or not".
The actual stopping point is the first True; the last point always stops.
"""
from __future__ import annotations

import numpy as np


def first_stop(stop: np.ndarray) -> np.ndarray:
    """[N, K] bool → stopping index per sketch [N]."""
    stop = stop.copy()
    stop[:, -1] = True  # always stop at 100%
    return stop.argmax(1)


def fixed_threshold(confidence: np.ndarray, threshold: float) -> np.ndarray:
    """Team's shared baseline rule: stop when the maximum class probability is at or above threshold."""
    return confidence >= threshold


def stopping_metrics(stop_index: np.ndarray, preds: np.ndarray, labels: np.ndarray,
                     fractions: np.ndarray, n_obs: np.ndarray | None = None) -> dict:
    """Stopping index [N], per-point predictions [N, K], labels [N] → early prediction metrics.

    Harmful Gap: fraction of sketches that would have been correct on the complete sketch (100%) but are wrong because they stopped early.
    Accumulated conditional Harmful Gap: the Harmful Gap among only the sketches that stopped by time t (Ringel et al., 2024).

    If n_obs [N, K] (number of observed points per step) is given, compute is reported too. Same rule as qd/evaluate.py:
    if the number of observed points equals that of the previous step, the model does not predict again.
      points_recompute : total points computed by the model when the full prefix is re-run at every step
      points_streaming : points computed when the state is kept (= points observed up to the stopping point)
      readouts         : number of times a prediction is read
    FLOPs = points × FLOPs per point + readouts × head FLOPs (qd/flops.py).
    """
    rows = np.arange(len(labels))
    correct = preds[rows, stop_index] == labels
    harmful = (preds[:, -1] == labels) & ~correct
    accumulated = []
    for k in range(len(fractions)):
        stopped = stop_index <= k
        accumulated.append(float(harmful[stopped].mean()) if stopped.any() else None)
    result = {
        "stopping_accuracy": float(correct.mean()),
        "mean_earliness": float(fractions[stop_index].mean()),
        "harmful_gap": float(harmful.mean()),
        "max_accumulated_harmful_gap": max(a for a in accumulated if a is not None),
        "accumulated_harmful_gap": accumulated,
        "stop_share": [float((stop_index == k).mean()) for k in range(len(fractions))],
    }
    if n_obs is not None:
        is_new = np.ones_like(n_obs, dtype=bool)
        is_new[:, 1:] = n_obs[:, 1:] != n_obs[:, :-1]                       # only steps where a new point arrived
        visited = np.arange(n_obs.shape[1])[None, :] <= stop_index[:, None]  # up to the stopping point
        used = is_new & visited
        result["points_recompute"] = float((n_obs * used).sum(1).mean())
        result["points_streaming"] = float(n_obs[rows, stop_index].mean())
        result["readouts"] = float(used.sum(1).mean())
    return result


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """ECE: |mean confidence − actual accuracy| per confidence bin, averaged with weights given by bin size."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        here = bins == b
        if here.any():
            ece += here.mean() * abs(confidence[here].mean() - correct[here].mean())
    return float(ece)


def earliness_at_accuracy(curve: list[dict], target_accuracy: float) -> float | None:
    """Linearly interpolate the Mean Earliness at the point where the (accuracy, earliness) curve reaches the target accuracy."""
    points = sorted((p["stopping_accuracy"], p["mean_earliness"]) for p in curve)
    acc = np.array([p[0] for p in points])
    earl = np.array([p[1] for p in points])
    if not (acc[0] <= target_accuracy <= acc[-1]):
        return None  # the curve never reaches that accuracy
    return float(np.interp(target_accuracy, acc, earl))
