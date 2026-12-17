"""Validation partitioning, frozen policy choices, and matched controls."""
import inspect
import unittest

import numpy as np

from qd_exp.ecec import apply_threshold, ecec_scores, tune_threshold
from qd_exp.protocol import (offline_records, select_policies, stratified_partition,
                             tradeoff_curve, validation_tradeoff_thresholds)


def synthetic_validation(per_class=20, num_classes=3):
    labels = np.repeat(np.arange(num_classes, dtype=np.int64), per_class)
    fractions = np.arange(1, 11) / 10
    lengths = 8 + np.arange(len(labels)) % 7
    prefixes = np.ceil(lengths[:, None] * fractions[None, :] - 1e-9).astype(np.int64)
    probabilities = np.empty((len(labels), 10, num_classes), dtype=np.float64)
    for i, label in enumerate(labels):
        for k in range(10):
            if k and prefixes[i, k] == prefixes[i, k - 1]:
                probabilities[i, k] = probabilities[i, k - 1]
                continue
            prediction = label if k >= 5 else (label + 1 + i % (num_classes - 1)) % num_classes
            confidence = .55 + .04 * k
            probabilities[i, k] = (1 - confidence) / (num_classes - 1)
            probabilities[i, k, prediction] = confidence
    return {"probabilities": probabilities, "labels": labels, "lengths": lengths,
            "prefix_lengths": prefixes}, fractions


class PartitionTests(unittest.TestCase):
    def test_official_validation_is_disjoint_balanced_40_40_20(self):
        labels = np.repeat(np.arange(20), 2500)
        parts = stratified_partition(labels, seed=0)
        self.assertEqual({key: len(value) for key, value in parts.items()},
                         {"fit": 20000, "tune": 20000, "audit": 10000})
        joined = np.concatenate(list(parts.values()))
        np.testing.assert_array_equal(np.sort(joined), np.arange(50000))
        self.assertEqual(len(np.unique(joined)), 50000)
        for key, count in [("fit", 1000), ("tune", 1000), ("audit", 500)]:
            self.assertEqual(parts[key].dtype, np.dtype(np.int64))
            self.assertTrue(np.all(np.diff(parts[key]) > 0))
            np.testing.assert_array_equal(np.bincount(labels[parts[key]], minlength=20),
                                          np.full(20, count))

    def test_partition_reproducibility_and_small_classes(self):
        labels = np.repeat(np.arange(3), 5)
        first = stratified_partition(labels, seed=9)
        repeat = stratified_partition(labels, seed=9)
        changed = stratified_partition(labels, seed=10)
        for key in first:
            np.testing.assert_array_equal(first[key], repeat[key])
        self.assertTrue(any(not np.array_equal(first[key], changed[key]) for key in first))
        self.assertEqual({key: len(value) for key, value in first.items()},
                         {"fit": 6, "tune": 6, "audit": 3})
        with self.assertRaises(ValueError):
            stratified_partition(np.array([0, 0, 1, 1]))


class MatchedThresholdTests(unittest.TestCase):
    def test_exact_constrained_search_matches_exhaustive_nonmonotonic(self):
        rng = np.random.default_rng(827)
        for observations in (1, 2, 5, 10):
            fractions = np.arange(1, observations + 1) / observations
            for target in (0., .25, .5, .8, 1.):
                for _ in range(12):
                    scores = rng.choice([0., .1, .2, .4, .8, 1.], size=(19, observations))
                    predictions = rng.integers(0, 4, size=scores.shape)
                    labels = rng.integers(0, 4, size=len(scores))
                    levels = np.unique(scores)
                    candidates = np.r_[0., (levels[:-1] + levels[1:]) / 2,
                                       np.nextafter(1., np.inf)]
                    possibilities = []
                    for threshold in candidates:
                        stop = apply_threshold(scores, threshold)
                        accuracy = float((predictions[np.arange(len(scores)), stop] == labels).mean())
                        early = float(fractions[stop].mean())
                        possibilities.append((accuracy, early, float(threshold)))
                    feasible = [row for row in possibilities if row[0] >= target - 1e-12]
                    if feasible:
                        expected = min(feasible, key=lambda row: (row[1], -row[0], row[2]))
                    else:
                        expected = min(possibilities, key=lambda row: (-row[0], row[1], row[2]))
                    result = tune_threshold(scores, predictions, labels, fractions,
                                            alpha=.8, target_accuracy=target)
                    self.assertEqual(result["target_met_on_tune"], bool(feasible))
                    self.assertAlmostEqual(result["accuracy"], expected[0], places=12)
                    self.assertAlmostEqual(result["earliness"], expected[1], places=12)
                    self.assertEqual(result["threshold"], expected[2])

    def test_unattainable_target_falls_back_to_max_accuracy(self):
        scores = np.array([[.2, .7, .9], [.3, .6, .8]])
        predictions = np.array([[0, 0, 1], [1, 1, 1]])
        labels = np.array([0, 0])
        choice = tune_threshold(scores, predictions, labels, [.1, .5, 1.], target_accuracy=1.)
        self.assertFalse(choice["target_met_on_tune"])
        self.assertEqual(choice["accuracy"], .5)
        self.assertAlmostEqual(choice["earliness"], .1)
        for target in (-.1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                tune_threshold(scores, predictions, labels, [.1, .5, 1.], target_accuracy=target)


class FrozenPolicyTests(unittest.TestCase):
    def test_selection_uses_fit_and_tune_and_returns_frozen_rules(self):
        data, fractions = synthetic_validation(per_class=5)
        policies, selection, parts = select_policies(data, fractions, seed=4)
        self.assertEqual([p["key"] for p in policies],
                         ["fixed_090", "ecec", "fixed_validation_matched"])
        self.assertEqual(policies[0]["threshold"], .9)
        self.assertEqual(selection["partition_counts"], {"fit": 6, "tune": 6, "audit": 3})
        self.assertFalse(selection["formal_risk_guarantee"])
        self.assertTrue(selection["checkpoint_selection_reused_validation"])
        self.assertEqual(set(selection["audit"]), {p["key"] for p in policies})
        for spec in policies:
            records = offline_records(data, spec)
            self.assertEqual(records["stop_index"].shape, data["labels"].shape)
            self.assertNotIn("latency", records)
            self.assertNotIn("flops", records)
            self.assertTrue(np.all((records["stop_index"] >= 0) & (records["stop_index"] < 10)))

    def test_audit_predictions_cannot_change_fitted_table_or_selected_thresholds(self):
        data, fractions = synthetic_validation()
        policies, selection, parts = select_policies(data, fractions, seed=15)
        changed = {key: value.copy() for key, value in data.items()}
        changed["probabilities"][parts["audit"]] = 0.0
        changed["probabilities"][parts["audit"], :, 0] = 1.0
        other_policies, other_selection, other_parts = select_policies(changed, fractions, seed=15)
        for key in parts:
            np.testing.assert_array_equal(parts[key], other_parts[key])
        np.testing.assert_array_equal(policies[1]["table"], other_policies[1]["table"])
        for first, other in zip(policies, other_policies):
            self.assertEqual(first["threshold"], other["threshold"])
        self.assertEqual(selection["ecec"], other_selection["ecec"])
        self.assertEqual(selection["fixed_validation_matched"], other_selection["fixed_validation_matched"])
        self.assertNotEqual(selection["audit"], other_selection["audit"])

    def test_duplicate_prefixes_do_not_add_fusion_evidence(self):
        data, fractions = synthetic_validation()
        policies, _, _ = select_policies(data, fractions)
        predictions = data["probabilities"].argmax(-1)
        scores = ecec_scores(predictions, policies[1]["table"], data["prefix_lengths"])
        duplicate = np.diff(data["prefix_lengths"], axis=1) == 0
        self.assertTrue(duplicate.any())
        np.testing.assert_array_equal(scores[:, 1:][duplicate], scores[:, :-1][duplicate])

    def test_test_labels_are_not_selection_inputs_and_curve_thresholds_are_frozen(self):
        data, fractions = synthetic_validation()
        self.assertFalse(any("test" in name for name in inspect.signature(select_policies).parameters))
        with self.assertRaises(TypeError):
            select_policies(data, fractions, test_data=data)
        policies, _, _ = select_policies(data, fractions)
        fixed_thresholds = validation_tradeoff_thresholds(data, policies[1])
        snapshot = list(fixed_thresholds)
        test_data = {key: value.copy() for key, value in data.items()}
        curve = tradeoff_curve(test_data, policies[1], fixed_thresholds, fractions)
        test_data["labels"] = (test_data["labels"] + 1) % 3
        other_curve = tradeoff_curve(test_data, policies[1], fixed_thresholds, fractions)
        self.assertEqual(fixed_thresholds, snapshot)
        self.assertEqual([row["threshold"] for row in curve], fixed_thresholds)
        self.assertEqual([row["threshold"] for row in other_curve], fixed_thresholds)
        self.assertTrue(any(a["stopping_accuracy"] != b["stopping_accuracy"]
                            for a, b in zip(curve, other_curve)))


if __name__ == "__main__":
    unittest.main()
