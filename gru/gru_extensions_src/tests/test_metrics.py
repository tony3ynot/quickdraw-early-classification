import json
import unittest

import numpy as np

from qd_exp.metrics import expected_calibration_error, summarize_policy, summarize_predictions


class CalibrationTests(unittest.TestCase):
    def test_zero_one_and_empty(self):
        self.assertAlmostEqual(expected_calibration_error([0, 1, 0.5], [False, True, True], 2), 1 / 6)
        self.assertEqual(expected_calibration_error([0, 1], [False, True]), 0)
        self.assertIsNone(expected_calibration_error([], []))

    def test_reject_invalid_confidences(self):
        for conf in ([-0.1], [1.1], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                expected_calibration_error(conf, [True])


class PredictionTests(unittest.TestCase):
    def test_curves_margin_history_and_duplicate_prefix(self):
        p = np.array([[[0.9, 0.1], [0.7, 0.3], [0.8, 0.2]],
                      [[0.6, 0.4], [0.6, 0.4], [0.3, 0.7]]])
        summary = summarize_predictions(p, np.array([0, 1]), [0.1, 0.5, 1],
                                        np.array([3, 2]), np.array([[1, 2, 3], [1, 1, 2]]))
        np.testing.assert_allclose(summary["accuracy_by_fraction"], [0.5, 0.5, 1])
        np.testing.assert_allclose(summary["mean_confidence_by_fraction"], [0.75, 0.65, 0.75])
        np.testing.assert_allclose(summary["ece15_by_fraction"], [0.35, 0.45, 0.25])
        self.assertEqual(summary["final_accuracy"], 1)
        self.assertAlmostEqual(summary["margin_monotonic_violation_rate"], 2 / 3)
        self.assertAlmostEqual(summary["prediction_change_rate"], 1 / 3)
        self.assertEqual(summary["n_distinct_prefix_transitions"], 3)

    def test_empty_predictions_are_json_safe(self):
        summary = summarize_predictions(np.empty((0, 2, 2)), np.empty(0, dtype=int), [0.5, 1],
                                        np.empty(0, dtype=int), np.empty((0, 2), dtype=int))
        self.assertEqual(summary["accuracy_by_fraction"], [None, None])
        self.assertIsNone(summary["margin_monotonic_violation_rate"])
        json.dumps(summary, allow_nan=False)


class PolicyTests(unittest.TestCase):
    def fixture(self):
        return {"stop_index": np.array([0, 1, 2]), "pred": np.array([1, 1, 0]),
                "observed_points": np.array([1, 3, 8]), "latency": np.array([0.001, 0.002, 0.003]),
                "points_processed": np.array([1, 4, 8]), "n_readouts": np.array([1, 2, 3]),
                "policy_arithmetic_ops": np.array([0, 5, 10])}

    def summarize(self, records):
        return summarize_policy(records, np.array([0, 1, 0]), np.array([8, 5, 8]), [0.1, 0.5, 1],
                                np.array([0, 0, 0]), {"d_model": 2, "hidden_size": 2, "n_layers": 2}, 2)

    def test_harmful_gap_is_not_net_accuracy_difference(self):
        summary = self.summarize(self.fixture())
        self.assertAlmostEqual(summary["stopping_accuracy"], 2 / 3)
        self.assertAlmostEqual(summary["full_accuracy"], 2 / 3)
        self.assertAlmostEqual(summary["harmful_gap"], 1 / 3)
        np.testing.assert_allclose(summary["cumulative_conditional_harmful_gap_by_fraction"], [1, 0.5, 1 / 3])
        self.assertEqual(summary["max_cumulative_conditional_harmful_gap"], 1)
        self.assertAlmostEqual(summary["mean_earliness"], (0.1 + 0.5 + 1) / 3)
        self.assertAlmostEqual(summary["mean_actual_observed_fraction"], 0.575)

    def test_measured_time_and_controller_ops_counted_separately(self):
        summary = self.summarize(self.fixture())
        self.assertEqual(summary["model_cumulative_flops_mean"], 242)
        self.assertEqual(summary["policy_arithmetic_ops_mean"], 5)
        self.assertEqual(summary["cumulative_flops_mean"], 247)
        self.assertEqual(summary["cumulative_latency_ms"]["mean"], 2)
        self.assertEqual(summary["cumulative_latency_ms"]["median"], 2)
        self.assertAlmostEqual(summary["cumulative_latency_ms"]["p95"], 2.9)

    def test_missing_or_nan_timing_does_not_fabricate_measurement(self):
        records = self.fixture()
        records["latency"] = np.array([np.nan, np.nan, np.nan])
        del records["points_processed"]
        summary = self.summarize(records)
        self.assertIsNone(summary["cumulative_latency_ms"]["mean"])
        self.assertIsNone(summary["cumulative_flops_mean"])
        self.assertIsNone(summary["model_cumulative_flops_mean"])
        self.assertEqual(summary["latency_measured_samples"], 0)
        json.dumps(summary, allow_nan=False)

    def test_empty_early_stop_groups_have_no_conditional_risk(self):
        records = self.fixture()
        records["stop_index"][:] = 2
        summary = self.summarize(records)
        self.assertEqual(summary["cumulative_conditional_harmful_gap_by_fraction"][:2], [None, None])
        self.assertEqual(summary["stop_distribution"][0]["share"], 0)
        self.assertIsNone(summary["stop_distribution"][0]["accuracy"])


if __name__ == "__main__":
    unittest.main()
