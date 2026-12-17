"""ECEC decision fusion for a frozen GRU; NumPy only.

Reference: Lv et al., IEEE Access 2019, DOI 10.1109/ACCESS.2019.2929644,
Equations (3), (7), (8). Author paper, including its full equations:
https://www.researchgate.net/publication/334532344_An_Effective_Confidence-Based_Early_Classification_of_Time_Series

r[k,a,y] estimates P(true=y | prefix-k prediction=a). Equation (7) is
    C_t(a_t) = 1 - product_{k<=t}(1 - r[k,a_k,a_t]).
It uses off-diagonal confusion probabilities too; it does not reset when the
predicted class changes. The independence assumption does not make this score
a calibrated posterior for correlated outputs of one recurrent classifier.

Adaptations: one frozen GRU replaces independent prefix classifiers; held-out
validation replaces five-fold classifier retraining; duplicate observed point
counts add no evidence. Unseen predicted-class rows fall back to fit-set class
priors. Optional additive smoothing defaults to zero (empirical ratios).
"""
from __future__ import annotations

import numpy as np


def _integer_array(value, name: str, ndim: int) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a {ndim}-D integer array")
    return array.astype(np.int64, copy=False)


def _prediction_array(predictions) -> np.ndarray:
    predictions = _integer_array(predictions, "predictions", 2)
    if not predictions.shape[0] or not predictions.shape[1] or np.any(predictions < 0):
        raise ValueError("predictions must be nonempty and nonnegative")
    return predictions


def _table_array(table) -> np.ndarray:
    table = np.asarray(table, dtype=np.float64)
    if (table.ndim != 3 or table.shape[1] != table.shape[2]
            or not table.shape[0] or table.shape[1] < 2):
        raise ValueError("table must have shape [observation, predicted class, true class]")
    if not np.isfinite(table).all() or np.any((table < 0) | (table > 1)):
        raise ValueError("table probabilities must be finite and in [0,1]")
    if not np.allclose(table.sum(-1), 1.0, rtol=0, atol=1e-10):
        raise ValueError("Each conditional-probability row must sum to one")
    return table


def _score_array(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]:
        raise ValueError("scores must be a nonempty [sketch, observation] array")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be finite and in [0,1]")
    return scores


def fit_precision(predictions, labels, num_classes: int,
                  smoothing: float = 0.0) -> np.ndarray:
    """Estimate full conditional confusion tables from the fit subset only.

    Despite the short public function name, this returns every conditional
    true-class probability, not just diagonal precision values.
    """
    predictions = _prediction_array(predictions)
    labels = _integer_array(labels, "labels", 1)
    if labels.shape != (len(predictions),):
        raise ValueError("labels and predictions disagree in sketch count")
    if int(num_classes) != num_classes or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least two")
    classes = int(num_classes)
    if (predictions.max() >= classes or labels.min() < 0 or labels.max() >= classes):
        raise ValueError("Class indices exceed the configured number of classes")
    smoothing = float(smoothing)
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("smoothing must be finite and nonnegative")
    prior = np.bincount(labels, minlength=classes).astype(np.float64) / len(labels)
    table = np.empty((predictions.shape[1], classes, classes), dtype=np.float64)
    for k in range(predictions.shape[1]):
        cells = np.bincount(predictions[:, k] * classes + labels,
                            minlength=classes * classes).reshape(classes, classes)
        numerator = cells.astype(np.float64) + smoothing
        denominator = numerator.sum(1, keepdims=True)
        np.divide(numerator, denominator, out=table[k], where=denominator > 0)
        missing = cells.sum(1) == 0
        table[k, missing] = prior
    return table


def ecec_scores(predictions, table, prefix_lengths=None) -> np.ndarray:
    """Compute all confidence traces without using any true test labels."""
    predictions = _prediction_array(predictions)
    table = _table_array(table)
    n, observations = predictions.shape
    if table.shape[0] != observations or predictions.max() >= table.shape[1]:
        raise ValueError("Prediction shape/class range does not match the fitted table")
    if prefix_lengths is None:
        is_new = np.ones_like(predictions, dtype=bool)
    else:
        lengths = _integer_array(prefix_lengths, "prefix_lengths", 2)
        if lengths.shape != predictions.shape or np.any(lengths < 1) or np.any(np.diff(lengths, axis=1) < 0):
            raise ValueError("prefix_lengths must match predictions and be positive/nondecreasing")
        is_new = np.concatenate((np.ones((n, 1), dtype=bool), np.diff(lengths, axis=1) > 0), axis=1)
        if np.any((~is_new[:, 1:]) & (predictions[:, 1:] != predictions[:, :-1])):
            raise ValueError("Duplicate prefix lengths must reuse the same prediction")
    survival = np.ones((n, table.shape[1]), dtype=np.float64)
    scores = np.empty((n, observations), dtype=np.float64)
    rows = np.arange(n)
    for k in range(observations):
        new_rows = rows[is_new[:, k]]
        survival[new_rows] *= 1.0 - table[k, predictions[new_rows, k], :]
        scores[:, k] = 1.0 - survival[rows, predictions[:, k]]
        if k:
            duplicate = ~is_new[:, k]
            scores[duplicate, k] = scores[duplicate, k - 1]
    return scores


class ECECState:
    """One sketch's online fusion state; instantiate/reset at each new sketch."""

    def __init__(self, table):
        self.table = _table_array(table)
        self.reset()

    def reset(self):
        self.survival = np.ones(self.table.shape[1], dtype=np.float64)
        self.last_index = -1
        self.last_pred = None
        self.score = 0.0

    def update(self, k: int, pred: int, is_new: bool = True) -> float:
        k, pred = int(k), int(pred)
        if k <= self.last_index or k >= self.table.shape[0] or not 0 <= pred < self.table.shape[1]:
            raise ValueError("Invalid observation index/order or predicted class")
        if not is_new:
            if self.last_pred is None or pred != self.last_pred:
                raise ValueError("A duplicate observation must reuse an existing prediction")
        else:
            self.survival *= 1.0 - self.table[k, pred]
            self.score = float(1.0 - self.survival[pred])
        self.last_index, self.last_pred = k, pred
        return self.score


def apply_threshold(scores, theta: float) -> np.ndarray:
    """Return first eligible observation; always fall back to the final one.

    A finite theta just above one explicitly denotes the force-final endpoint.
    """
    scores = _score_array(scores)
    theta = float(theta)
    if not np.isfinite(theta) or theta < 0:
        raise ValueError("theta must be finite and nonnegative")
    eligible = scores >= theta
    eligible[:, -1] = True
    return eligible.argmax(axis=1)


def tune_threshold(scores, predictions, labels, fractions, alpha: float = 0.8,
                   target_accuracy: float | None = None) -> dict:
    """Find the exact optimum over midpoint-equivalent threshold regions.

    Exhaustive sample-by-candidate evaluation is quadratic. A sample's stop
    changes only when a confidence that is a strict prefix record is crossed.
    Each such event stores changes in correctness and nominal observed fraction.
    Sorting and accumulating these events gives all distinct policy outcomes in
    O(N*K*log(N*K)) time and O(N*K) memory. Class changes/nonmonotone scores are
    fully supported. Ties prefer accuracy, then earlier stopping, then a smaller
    threshold. Zero and the force-final endpoint are added to the paper's
    midpoint candidates so both boundary policies are available.
    """
    scores = _score_array(scores)
    predictions = _prediction_array(predictions)
    labels = _integer_array(labels, "labels", 1)
    fractions = np.asarray(fractions, dtype=np.float64)
    n, observations = scores.shape
    if predictions.shape != scores.shape or labels.shape != (n,):
        raise ValueError("Scores, predictions, and labels have inconsistent shapes")
    if (fractions.shape != (observations,) or not np.isfinite(fractions).all()
            or fractions[0] <= 0 or fractions[-1] != 1.0 or np.any(np.diff(fractions) <= 0)):
        raise ValueError("fractions must increase strictly from >0 through 1.0")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    if np.any(labels < 0):
        raise ValueError("labels must be nonnegative")
    correct = predictions == labels[:, None]
    rows = np.arange(n)
    last_record = np.zeros(n, dtype=np.int64)
    record_score = scores[:, 0].copy()
    values, accuracy_changes, fraction_changes = [], [], []

    def event(mask, next_index):
        changed_rows = rows[mask]
        previous = last_record[mask]
        if changed_rows.size:
            values.append(record_score[mask].copy())
            accuracy_changes.append(correct[changed_rows, next_index].astype(np.int64)
                                    - correct[changed_rows, previous].astype(np.int64))
            fraction_changes.append(fractions[next_index] - fractions[previous])

    for k in range(1, observations):
        higher = scores[:, k] > record_score
        event(higher, k)
        last_record[higher] = k
        record_score[higher] = scores[higher, k]
    event(last_record < observations - 1, observations - 1)
    first_correct = int(correct[:, 0].sum())
    first_fraction = float(n * fractions[0])
    threshold_parts = [np.array([0.0])]
    correct_parts = [np.array([first_correct], dtype=np.int64)]
    fraction_parts = [np.array([first_fraction])]
    event_count = 0
    if values:
        values = np.concatenate(values)
        changes = np.concatenate(accuracy_changes)
        delays = np.concatenate(fraction_changes)
        order = np.argsort(values, kind="stable")
        values, changes, delays = values[order], changes[order], delays[order]
        starts = np.r_[0, np.flatnonzero(np.diff(values) != 0) + 1]
        levels = values[starts]
        event_count = len(values)
        correct_parts.append(first_correct + np.cumsum(np.add.reduceat(changes, starts)))
        fraction_parts.append(first_fraction + np.cumsum(np.add.reduceat(delays, starts)))
        # Use the next GLOBAL confidence level, including non-record scores,
        # to produce a representative of the original midpoint policy region.
        all_levels = np.unique(scores)
        next_positions = np.searchsorted(all_levels, levels, side="right")
        next_levels = np.full(len(levels), np.nextafter(1.0, np.inf))
        available = next_positions < len(all_levels)
        next_levels[available] = all_levels[next_positions[available]]
        thresholds = levels + (next_levels - levels) / 2.0
        thresholds = np.where(thresholds > levels, thresholds, next_levels)
        thresholds[~available] = np.nextafter(1.0, np.inf)
        threshold_parts.append(thresholds)
    # Include force-final explicitly, even if it duplicates a previous region.
    threshold_parts.append(np.array([np.nextafter(1.0, np.inf)]))
    correct_parts.append(np.array([correct[:, -1].sum()], dtype=np.int64))
    fraction_parts.append(np.array([float(n)]))
    thresholds = np.concatenate(threshold_parts)
    accuracies = np.concatenate(correct_parts).astype(np.float64) / n
    earliness = np.concatenate(fraction_parts) / n
    costs = alpha * (1.0 - accuracies) + (1.0 - alpha) * earliness
    target_met = None
    if target_accuracy is None:
        tied = np.flatnonzero(costs <= costs.min() + 1e-12)
        tied = tied[accuracies[tied] >= accuracies[tied].max() - 1e-12]
        tied = tied[earliness[tied] <= earliness[tied].min() + 1e-12]
    else:
        target_accuracy = float(target_accuracy)
        if not np.isfinite(target_accuracy) or not 0 <= target_accuracy <= 1:
            raise ValueError("target_accuracy must be in [0,1]")
        tied = np.flatnonzero(accuracies >= target_accuracy - 1e-12)
        target_met = bool(len(tied))
        if not target_met:
            tied = np.flatnonzero(accuracies >= accuracies.max() - 1e-12)
        tied = tied[earliness[tied] <= earliness[tied].min() + 1e-12]
        tied = tied[accuracies[tied] >= accuracies[tied].max() - 1e-12]
    best = int(tied[np.argmin(thresholds[tied])])
    theta = float(thresholds[best])
    # Recompute the selected policy once to avoid cumulative floating error in
    # the reported metrics and independently confirm the sweep's output.
    stop = apply_threshold(scores, theta)
    accuracy = float(correct[rows, stop].mean())
    early = float(fractions[stop].mean())
    if not np.isclose(accuracy, accuracies[best], rtol=0, atol=1e-12):
        raise AssertionError("Threshold-event sweep correctness accounting disagrees")
    return {"threshold": theta, "accuracy": accuracy, "stopping_accuracy": accuracy,
            "earliness": early, "mean_earliness": early,
            "cost": float(alpha * (1.0 - accuracy) + (1.0 - alpha) * early),
            "alpha": alpha, "force_final": bool(theta > 1),
            "target_accuracy": target_accuracy, "target_met_on_tune": target_met,
            "selection": ("minimize alpha*(1-accuracy)+(1-alpha)*nominal_earliness" if target_accuracy is None
                          else "minimum earliness attaining ECEC validation accuracy; otherwise maximum attainable accuracy"),
            "search": "exact midpoint-equivalent event sweep plus boundary policies",
            "n_candidates": int(len(thresholds)), "n_policy_events": int(event_count),
            "tie_break": ("accuracy descending, earliness ascending, threshold ascending" if target_accuracy is None
                          else "feasible accuracy constraint, then earliness ascending, accuracy descending, threshold ascending")}
