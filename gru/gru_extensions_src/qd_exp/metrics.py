"""NumPy diagnostics for frozen-prefix predictions and measured stop policies.

All rates are fractions in [0, 1], not percentages. Harmful gap is the observed
event ``full prediction correct AND early prediction wrong``; it is neither the
net accuracy difference nor a statistical guarantee. Full predictions are used
only for evaluation, never by the online stopping rule.

Matrix operation costs use the baseline convention (one MAC = one FLOP).
Controller arithmetic, when supplied, is reported separately and also added to
the combined estimate. Neither estimate is a hardware instruction counter, and
the baseline's excluded nonlinearities/normalization remain excluded.
"""
from __future__ import annotations

import numpy as np

from qd_gru.flops import flops_per_point, head_flops


def _vector(value, name: str, length: int | None = None, integer: bool = False):
    array = np.asarray(value)
    if array.ndim != 1 or (length is not None and len(array) != length):
        raise ValueError(f"{name} must be a vector" + (f" of length {length}" if length is not None else ""))
    if integer:
        if array.size and (not np.issubdtype(array.dtype, np.integer)
                           or np.issubdtype(array.dtype, np.bool_)):
            raise ValueError(f"{name} must contain integers")
        return array.astype(np.int64, copy=False)
    return array.astype(np.float64, copy=False)


def _fractions(fractions):
    f = _vector(fractions, "fractions")
    if (not len(f) or not np.isfinite(f).all() or f[0] <= 0 or f[-1] > 1
            or not np.isclose(f[-1], 1.0) or np.any(np.diff(f) <= 0)):
        raise ValueError("fractions must strictly increase from >0 through 1.0")
    return f


def _mean_or_none(value):
    value = np.asarray(value)
    return float(value.mean(dtype=np.float64)) if value.size else None


def expected_calibration_error(confidences, correct, n_bins: int = 15):
    """Equal-width top-label ECE; empty input returns None.

    Bins are [j/B, (j+1)/B), with confidence 1 included in the last bin.
    Confidence 0 is included in the first bin. Different boundary conventions
    can give slightly different ECE values at exact internal bin edges.
    """
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    conf = _vector(confidences, "confidences")
    truth = np.asarray(correct)
    if truth.ndim != 1 or len(truth) != len(conf):
        raise ValueError("correct must match confidences")
    if truth.size and not np.isin(truth, [False, True]).all():
        raise ValueError("correct must contain booleans or 0/1")
    if not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 1)):
        raise ValueError("confidences must be finite in [0,1]")
    if not len(conf):
        return None
    indices = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(indices, minlength=n_bins)
    sum_conf = np.bincount(indices, weights=conf, minlength=n_bins)
    sum_correct = np.bincount(indices, weights=truth.astype(np.float64), minlength=n_bins)
    used = counts > 0
    # Weighting each bin's mean gap by its count cancels the bin denominator.
    return float(np.abs(sum_correct[used] - sum_conf[used]).sum() / len(conf))


def summarize_predictions(probabilities, labels, fractions, lengths, prefix_lengths):
    """Summarize all prefixes without stopping; input probabilities [N,K,C].

    Margin monotonicity is checked against the maximum margin at *all previous
    distinct observed prefixes*. Duplicate ceil(N*f) lengths do not add a new
    observation or inflate violation/change counts. A tolerance of 1e-7 avoids
    classifying FP32 roundoff alone as a margin decrease.
    """
    p = np.asarray(probabilities)
    if p.ndim != 3 or p.shape[2] < 2:
        raise ValueError("probabilities must have shape [N,K,C] with C>=2")
    n, k, c = p.shape
    f = _fractions(fractions)
    if k != len(f):
        raise ValueError("probability observation dimension disagrees with fractions")
    y = _vector(labels, "labels", n, integer=True)
    lengths = _vector(lengths, "lengths", n, integer=True)
    points = np.asarray(prefix_lengths)
    if points.shape != (n, k) or (points.size and not np.issubdtype(points.dtype, np.integer)):
        raise ValueError("prefix_lengths must be an integer [N,K] array")
    if np.any(lengths < 1) or np.any((y < 0) | (y >= c)):
        raise ValueError("invalid sketch lengths or labels")
    if (not np.isfinite(p).all() or np.any((p < 0) | (p > 1))
            or not np.allclose(p.sum(axis=-1, dtype=np.float64), 1, atol=2e-5, rtol=2e-5)):
        raise ValueError("probabilities must be finite class distributions")
    if (np.any(points < 1) or np.any(points > lengths[:, None])
            or np.any(np.diff(points, axis=1) < 0) or not np.array_equal(points[:, -1], lengths)):
        raise ValueError("prefix lengths must increase to each full sketch length")
    predictions = p.argmax(axis=-1)
    confidences = p.max(axis=-1)
    correct = predictions == y[:, None]
    new = np.ones((n, k), dtype=bool)
    if k > 1:
        new[:, 1:] = points[:, 1:] != points[:, :-1]
    margins = np.empty((n, k), dtype=np.float64)
    # Computing one time slice at a time avoids a second full [N,K,C] copy.
    for j in range(k):
        current = p[:, j, :].astype(np.float64, copy=True)
        positive = current[np.arange(n), y].copy()
        current[np.arange(n), y] = -np.inf
        margins[:, j] = positive - current.max(axis=-1)
    previous_max = np.maximum.accumulate(np.where(new, margins, -np.inf), axis=1)[:, :-1]
    eligible = new[:, 1:]
    violations = eligible & (margins[:, 1:] < previous_max - 1e-7)
    changes = eligible & (predictions[:, 1:] != predictions[:, :-1])
    denominator = int(eligible.sum())
    by_fraction = []
    for j in range(k):
        denom_j = int(new[:, j].sum()) if j else 0
        by_fraction.append(float(violations[:, j - 1].sum() / denom_j) if denom_j else None)
    acc = [_mean_or_none(correct[:, j]) for j in range(k)]
    return {
        "n_sketches": n,
        "fractions": f.tolist(),
        "accuracy_by_fraction": acc,
        "mean_accuracy_by_fraction": float(correct.mean(dtype=np.float64)) if n else None,
        "mean_confidence_by_fraction": [_mean_or_none(confidences[:, j]) for j in range(k)],
        "ece15_by_fraction": [expected_calibration_error(confidences[:, j], correct[:, j], 15) for j in range(k)],
        "final_accuracy": acc[-1],
        "margin_monotonic_violation_rate": float(violations.sum() / denominator) if denominator else None,
        "margin_monotonic_violation_rate_by_fraction": by_fraction,
        "prediction_change_rate": float(changes.sum() / denominator) if denominator else None,
        "n_distinct_prefix_transitions": denominator,
        "mean_true_margin_by_fraction": [_mean_or_none(margins[:, j]) for j in range(k)],
        "calibration_bins": 15,
        "calibration_bin_convention": "left-closed equal-width bins; confidence 1 in final bin",
        "margin_violation_tolerance": 1e-7,
    }


def _optional_nonnegative(records, key, n):
    if key not in records:
        return None
    value = _vector(records[key], key, n)
    if not np.isfinite(value).all() or np.any(value < 0):
        return None
    return value


def summarize_policy(records, labels, lengths, fractions, full_predictions,
                     model_config, num_classes):
    """Metrics for actual online records, or cached offline stop decisions.

    Missing/incomplete timings or operation counts remain None instead of being
    replaced with invented zero measurements. A latency distribution is reported
    only if every sketch has a finite nonnegative measured latency.
    """
    f = _fractions(fractions)
    y = _vector(labels, "labels", integer=True)
    n = len(y)
    lengths = _vector(lengths, "lengths", n, integer=True)
    full_predictions = _vector(full_predictions, "full_predictions", n, integer=True)
    stop = _vector(records["stop_index"], "stop_index", n, integer=True)
    pred = _vector(records["pred"], "pred", n, integer=True)
    if (num_classes < 2 or np.any(lengths < 1)
            or np.any((stop < 0) | (stop >= len(f)))
            or any(np.any((a < 0) | (a >= num_classes)) for a in (y, full_predictions, pred))):
        raise ValueError("Invalid labels, predictions, stop indices, or lengths")
    stop_fraction = f[stop]
    correct = pred == y
    full_correct = full_predictions == y
    harmful = full_correct & ~correct
    if "observed_points" in records:
        observed = _vector(records["observed_points"], "observed_points", n, integer=True)
        if np.any((observed < 1) | (observed > lengths)):
            raise ValueError("observed_points must lie in [1,length]")
    else:
        observed = np.minimum(lengths, np.maximum(1, np.ceil(lengths * stop_fraction - 1e-9).astype(np.int64)))
    cumulative_risks = []
    distribution = []
    for j, fraction in enumerate(f):
        here, cumulative = stop == j, stop <= j
        cumulative_count = int(cumulative.sum())
        harmful_count = int(harmful[cumulative].sum())
        risk = harmful_count / cumulative_count if cumulative_count else None
        cumulative_risks.append(risk)
        distribution.append({
            "fraction": float(fraction),
            "n_stopped_here": int(here.sum()),
            "share": float(here.mean()) if n else 0.0,
            "accuracy": _mean_or_none(correct[here]),
            "n_stopped_cumulative": cumulative_count,
            "harmful_gap_count_cumulative": harmful_count,
            "cumulative_conditional_harmful_gap": risk,
        })
    measured_latency = None
    measured_count = 0
    if "latency" in records:
        raw_latency = _vector(records["latency"], "latency", n)
        finite = np.isfinite(raw_latency) & (raw_latency >= 0)
        measured_count = int(finite.sum())
        if n and finite.all():
            measured_latency = raw_latency * 1000
    latency_summary = {
        "mean": _mean_or_none(measured_latency) if measured_latency is not None else None,
        "median": float(np.median(measured_latency)) if measured_latency is not None else None,
        "p95": float(np.percentile(measured_latency, 95)) if measured_latency is not None else None,
    }
    processed = _optional_nonnegative(records, "points_processed", n)
    readouts = _optional_nonnegative(records, "n_readouts", n)
    controller_ops = _optional_nonnegative(records, "policy_arithmetic_ops", n)
    model_cost = (processed * flops_per_point(model_config) + readouts * head_flops(model_config, num_classes)
                  if processed is not None and readouts is not None else None)
    combined = model_cost + controller_ops if model_cost is not None and controller_ops is not None else None
    risks = [risk for risk in cumulative_risks if risk is not None]
    stop_confidence = _optional_nonnegative(records, "confidence", n)
    stop_score = _optional_nonnegative(records, "policy_score", n)
    return {
        "n_sketches": n,
        "stopping_accuracy": _mean_or_none(correct),
        "mean_earliness": _mean_or_none(stop_fraction),
        "mean_actual_observed_fraction": _mean_or_none(observed / lengths),
        "full_accuracy": _mean_or_none(full_correct),
        "harmful_gap": _mean_or_none(harmful),
        "max_cumulative_conditional_harmful_gap": max(risks) if risks else None,
        "cumulative_conditional_harmful_gap_by_fraction": cumulative_risks,
        "stop_distribution": distribution,
        "model_cumulative_flops_mean": _mean_or_none(model_cost) if model_cost is not None else None,
        "policy_arithmetic_ops_mean": _mean_or_none(controller_ops) if controller_ops is not None else None,
        "cumulative_flops_mean": _mean_or_none(combined) if combined is not None else None,
        "cumulative_latency_ms": latency_summary,
        "latency_measured_samples": measured_count,
        "mean_points_processed": _mean_or_none(processed) if processed is not None else None,
        "mean_readouts": _mean_or_none(readouts) if readouts is not None else None,
        "mean_confidence_at_stop": _mean_or_none(stop_confidence) if stop_confidence is not None else None,
        "mean_policy_score_at_stop": _mean_or_none(stop_score) if stop_score is not None else None,
        "flops_convention": "model matrix MACs (1 MAC=1 FLOP) plus separately recorded controller scalar arithmetic; excluded model operations remain excluded",
        "harmful_gap_scope": "observed evaluation diagnostic, not a risk guarantee",
    }
