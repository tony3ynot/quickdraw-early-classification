import unittest

import numpy as np

from qd_exp.ecec import ECECState, apply_threshold, ecec_scores, fit_precision, tune_threshold


class ECECTests(unittest.TestCase):
    def test_conditional_confusion_orientation_and_unseen_row(self):
        predictions = np.array([[0, 1], [0, 1], [1, 1], [1, 1]])
        labels = np.array([0, 1, 0, 0])
        table = fit_precision(predictions, labels, 2)
        np.testing.assert_allclose(table[0], [[0.5, 0.5], [1.0, 0.0]])
        np.testing.assert_allclose(table[1, 1], [0.75, 0.25])
        np.testing.assert_allclose(table[1, 0], [0.75, 0.25])  # unseen prediction: fit prior
        smooth = fit_precision(predictions, labels, 2, smoothing=1.0)
        np.testing.assert_allclose(smooth[1, 0], [0.75, 0.25])

    def test_fusion_uses_off_diagonal_when_class_changes_and_skips_duplicate(self):
        table = np.array([[[0.8, 0.2], [0.3, 0.7]],
                          [[0.6, 0.4], [0.1, 0.9]],
                          [[0.4, 0.6], [0.2, 0.8]]])
        predictions = np.array([[0, 1, 1]])
        lengths = np.array([[1, 2, 2]])
        scores = ecec_scores(predictions, table, lengths)
        np.testing.assert_allclose(scores[0], [0.8, 0.92, 0.92])
        state = ECECState(table)
        online = [state.update(0, 0), state.update(1, 1), state.update(2, 1, False)]
        np.testing.assert_allclose(online, scores[0])
        state.reset()
        self.assertAlmostEqual(state.update(0, 0), 0.8)

    def test_online_and_vectorized_scores_agree(self):
        rng = np.random.default_rng(123)
        table = rng.dirichlet(np.ones(3), size=(10, 3))
        predictions = rng.integers(0, 3, size=(25, 10))
        lengths = np.tile(np.arange(1, 11), (25, 1))
        lengths[:, 5] = lengths[:, 4]
        predictions[:, 5] = predictions[:, 4]
        expected = ecec_scores(predictions, table, lengths)
        for row in range(len(predictions)):
            state = ECECState(table)
            actual = [state.update(k, predictions[row, k], k != 5) for k in range(10)]
            np.testing.assert_allclose(actual, expected[row], rtol=0, atol=1e-14)

    def test_threshold_equality_and_final_fallback(self):
        scores = np.array([[0.9, 0.1, 0.2], [0.3, 0.4, 0.1]])
        np.testing.assert_array_equal(apply_threshold(scores, 0.9), [0, 2])
        np.testing.assert_array_equal(apply_threshold(scores, np.nextafter(1., np.inf)), [2, 2])

    def test_exact_search_matches_exhaustive_nonmonotonic_scores(self):
        rng = np.random.default_rng(71)
        for observations in [1, 2, 5, 10]:
            fractions = np.arange(1, observations + 1) / observations
            for alpha in [0.0, 0.5, 0.8, 1.0]:
                for iteration in range(8):
                    scores = rng.choice([0.0, 0.1, 0.4, 0.8, 1.0], size=(13, observations))
                    predictions = rng.integers(0, 3, size=scores.shape)
                    labels = rng.integers(0, 3, size=len(scores))
                    levels = np.unique(scores)
                    candidates = [0.0] + ((levels[:-1] + levels[1:]) / 2).tolist() + [np.nextafter(1., np.inf)]
                    exhaustive = []
                    for theta in candidates:
                        stop = apply_threshold(scores, theta)
                        accuracy = (predictions[np.arange(len(scores)), stop] == labels).mean()
                        early = fractions[stop].mean()
                        exhaustive.append((alpha * (1 - accuracy) + (1 - alpha) * early, -accuracy, early, theta))
                    best = min(exhaustive)
                    actual = tune_threshold(scores, predictions, labels, fractions, alpha)
                    self.assertAlmostEqual(actual["cost"], best[0], places=12)
                    self.assertAlmostEqual(actual["accuracy"], -best[1], places=12)
                    self.assertAlmostEqual(actual["earliness"], best[2], places=12)

    def test_numeric_adjacent_scores_and_perfect_confidence(self):
        tiny = np.nextafter(0., 1.)
        scores = np.array([[0., tiny, 1.], [1., 0., 0.]])
        predictions = np.array([[0, 1, 1], [0, 1, 1]])
        labels = np.array([1, 1])
        result = tune_threshold(scores, predictions, labels, [0.1, 0.5, 1.0], 1.0)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertTrue(result["force_final"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_precision(np.array([[2]]), np.array([0]), 2)
        with self.assertRaises(ValueError):
            fit_precision(np.array([[0]]), np.array([0]), 2, smoothing=-1)
        table = np.tile(np.eye(2), (2, 1, 1))
        with self.assertRaises(ValueError):
            ecec_scores(np.array([[0, 1]]), table, np.array([[1, 1]]))
        with self.assertRaises(ValueError):
            tune_threshold(np.ones((1, 2)), np.array([[0, 0]]), np.array([0]), [.5, .9])


if __name__ == "__main__":
    unittest.main()
