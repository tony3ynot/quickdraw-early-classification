"""Validation-only policy selection and offline evaluation helpers (no Torch)."""
from __future__ import annotations

import numpy as np

from qd_exp.ecec import apply_threshold, ecec_scores, fit_precision, tune_threshold


def stratified_partition(labels, seed=0):
    """Official 50k validation -> disjoint 20k fit, 20k tune, 10k audit.

    Class balance is retained. Small smoke subsets use the same 40/40/20 rule.
    Checkpoint selection already used validation; these are held out from
    backbone training, not a fresh independent set for formal risk guarantees.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Nonempty validation labels required")
    rng = np.random.default_rng(seed)
    groups = {key: [] for key in ("fit", "tune", "audit")}
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        if len(idx) < 3:
            raise ValueError("Each validation class needs at least three samples; increase --valid-limit")
        rng.shuffle(idx)
        n_fit = max(1, int(len(idx) * .4))
        n_tune = max(1, int(len(idx) * .4))
        if n_fit + n_tune >= len(idx):
            n_tune = len(idx) - n_fit - 1
        for key, part in zip(groups, (idx[:n_fit], idx[n_fit:n_fit+n_tune], idx[n_fit+n_tune:])):
            groups[key].extend(part.tolist())
    return {key: np.sort(value).astype(np.int64) for key, value in groups.items()}


def policy_scores(data, spec):
    probabilities = np.asarray(data["probabilities"])
    predictions = probabilities.argmax(-1)
    if spec["type"] == "fixed":
        return probabilities.max(-1).astype(np.float64)
    if spec["type"] == "ecec":
        return ecec_scores(predictions, spec["table"], data["prefix_lengths"])
    raise ValueError("Unknown policy")


def offline_records(data, spec):
    """Evaluate a frozen rule without inventing latency or operation timings."""
    score = policy_scores(data, spec)
    stop = apply_threshold(score, spec["threshold"])
    p = data["probabilities"]
    predictions = p.argmax(-1)
    rows = np.arange(len(p))
    return {"stop_index": stop, "pred": predictions[rows, stop],
            "confidence": p.max(-1)[rows, stop], "policy_score": score[rows, stop],
            "observed_points": data["prefix_lengths"][rows, stop]}


def select_policies(valid_data, fractions, alpha=.8, smoothing=0.0, seed=0):
    """Use fit/tune only; return fixed0.90, ECEC, validation-matched fixed."""
    parts = stratified_partition(valid_data["labels"], seed)
    predictions = valid_data["probabilities"].argmax(-1)
    table = fit_precision(predictions[parts["fit"]], valid_data["labels"][parts["fit"]],
                          valid_data["probabilities"].shape[-1], smoothing)
    scores = ecec_scores(predictions, table, valid_data["prefix_lengths"])
    tune = parts["tune"]
    ecec_choice = tune_threshold(scores[tune], predictions[tune], valid_data["labels"][tune], fractions, alpha)
    fixed_choice = tune_threshold(valid_data["probabilities"][tune].max(-1), predictions[tune],
                                  valid_data["labels"][tune], fractions, alpha,
                                  target_accuracy=ecec_choice["stopping_accuracy"])
    policies = [
        {"type": "fixed", "threshold": .9, "key": "fixed_090", "label": "Fixed 0.90"},
        {"type": "ecec", "threshold": ecec_choice["threshold"], "table": table,
         "key": "ecec", "label": "ECEC"},
        {"type": "fixed", "threshold": fixed_choice["threshold"],
         "key": "fixed_validation_matched", "label": "Validation-matched fixed"},
    ]
    # The audit partition is measured only after both choices have been frozen.
    audit = parts["audit"]
    audit_results = {}
    for spec in policies:
        sub = {k: valid_data[k][audit] for k in ("probabilities", "labels", "lengths", "prefix_lengths")}
        rec = offline_records(sub, spec)
        audit_results[spec["key"]] = {
            "stopping_accuracy": float((rec["pred"] == sub["labels"]).mean()),
            "mean_earliness": float(np.asarray(fractions)[rec["stop_index"]].mean()),
        }
    selection = {"alpha": alpha, "smoothing": smoothing,
                 "partition_counts": {k: len(v) for k, v in parts.items()},
                 "ecec": ecec_choice, "fixed_validation_matched": fixed_choice,
                 "audit": audit_results,
                 "adaptation": "one frozen GRU; held-out validation; duplicate prefixes add no evidence",
                 "formal_risk_guarantee": False,
                 "checkpoint_selection_reused_validation": True}
    return policies, selection, parts


def validation_tradeoff_thresholds(valid_data, spec, count=51):
    """Freeze descriptive curve thresholds before looking at test labels."""
    scores = policy_scores(valid_data, spec)
    points = np.unique(np.r_[0., np.quantile(scores, np.linspace(0, 1, count)), np.nextafter(1., np.inf)])
    return points.tolist()


def tradeoff_curve(data, spec, thresholds, fractions):
    scores = policy_scores(data, spec)
    pred = data["probabilities"].argmax(-1)
    rows = np.arange(len(pred))
    result = []
    for threshold in thresholds:
        stop = apply_threshold(scores, threshold)
        result.append({"threshold": float(threshold),
                       "stopping_accuracy": float((pred[rows, stop] == data["labels"]).mean()),
                       "mean_earliness": float(np.asarray(fractions)[stop].mean())})
    return result
