"""Known-value, masking and gradient checks for the actual ranking objective."""
import unittest
from unittest.mock import patch

import numpy as np

from qd_exp.ranking_loss import (
    margin_ranking_loss_numpy,
    ranking_penalty_from_margins_numpy,
)

try:
    import torch
    from qd_exp.ranking_loss import (
        dense_cross_entropy,
        loss_components,
        margin_ranking_loss,
        ranking_penalty_from_margins,
    )
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class RankingReferenceTests(unittest.TestCase):
    def test_whole_history_not_only_adjacent_points(self):
        # The third point is above its predecessor but below the historical peak.
        self.assertAlmostEqual(ranking_penalty_from_margins_numpy([[0.8, 0.3, 0.6]], [3]), 0.7 / 3)

    def test_nondecreasing_and_length_one_have_no_penalty(self):
        self.assertEqual(ranking_penalty_from_margins_numpy([[-0.8, -0.2, 0.4]], [3]), 0)
        self.assertEqual(ranking_penalty_from_margins_numpy([[-0.5], [0.9]], [1, 1]), 0)

    def test_padding_and_global_valid_point_weight(self):
        margins = [[0.8, 0.3, 0.6, -100], [-0.2, -0.5, 200, -100]]
        # 0.5 + 0.2 + 0.3 over 3+2 valid points, not an equal sketch mean.
        self.assertAlmostEqual(ranking_penalty_from_margins_numpy(margins, [3, 2]), 0.2)

    def test_true_class_margin_uses_strongest_wrong_class(self):
        probabilities = np.array([[[0.8, 0.1, 0.1], [0.5, 0.4, 0.1], [0.6, 0.1, 0.3]]])
        # True margins: .7, .1, .3, hence penalties: 0,.6,.4.
        self.assertAlmostEqual(margin_ranking_loss_numpy(np.log(probabilities), [3], [0]), 1.0 / 3)

    def test_invalid_length_is_rejected(self):
        for lengths in ([0], [4], [1.5]):
            with self.assertRaises(ValueError):
                ranking_penalty_from_margins_numpy([[0.2, 0.1, 0.3]], lengths)


@unittest.skipIf(torch is None, "PyTorch unavailable; run gradient/training checks in the VM venv")
class RankingTorchTests(unittest.TestCase):
    def test_historical_targets_are_detached(self):
        margins = torch.tensor([[0.8, 0.3, 0.6]], dtype=torch.float64, requires_grad=True)
        penalty = ranking_penalty_from_margins(margins, torch.tensor([3]))
        penalty.backward()
        torch.testing.assert_close(penalty, torch.tensor(0.7 / 3, dtype=torch.float64))
        torch.testing.assert_close(margins.grad, torch.tensor([[0., -1 / 3, -1 / 3]], dtype=torch.float64))

    def test_actual_torch_objective_matches_independent_numpy_reference(self):
        rng = np.random.default_rng(3)
        array = rng.normal(size=(3, 6, 4)).astype(np.float32)
        lengths = np.array([6, 4, 1])
        labels = np.array([2, 0, 3])
        observed = margin_ranking_loss(torch.tensor(array), torch.tensor(lengths), torch.tensor(labels))
        expected = margin_ranking_loss_numpy(array, lengths, labels)
        self.assertAlmostEqual(observed.item(), expected, places=6)

    def test_padding_does_not_affect_loss_or_receive_gradient(self):
        logits = torch.tensor([[[1., 0.], [0., 1.], [-1., 1.]],
                               [[0., 1.], [3., 0.], [0., 3.]]], requires_grad=True)
        lengths, labels = torch.tensor([3, 1]), torch.tensor([0, 1])
        original = loss_components(logits, lengths, labels, 6.0)["loss"]
        altered = logits.detach().clone()
        altered[1, 1:] = torch.tensor([[100., -100.], [-100., 100.]])
        changed = loss_components(altered, lengths, labels, 6.0)["loss"]
        torch.testing.assert_close(original, changed)
        original.backward()
        torch.testing.assert_close(logits.grad[1, 1:], torch.zeros_like(logits.grad[1, 1:]))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_lambda_zero_is_exact_ce_without_evaluating_ranking(self):
        logits = torch.tensor([[[0., 1.], [2., 0.]]], requires_grad=True)
        lengths, labels = torch.tensor([2]), torch.tensor([0])
        expected = dense_cross_entropy(logits, lengths, labels)
        expected_grad = torch.autograd.grad(expected, logits)[0]
        with patch("qd_exp.ranking_loss.margin_ranking_loss", side_effect=AssertionError("must not run")):
            result = loss_components(logits, lengths, labels, 0.0)
        actual_grad = torch.autograd.grad(result["loss"], logits)[0]
        torch.testing.assert_close(expected, result["loss"], rtol=0, atol=0)
        torch.testing.assert_close(expected_grad, actual_grad, rtol=0, atol=0)
        self.assertIs(result["loss"], result["dense_ce"])
        self.assertEqual(result["ranking_loss"].item(), 0)

    def test_one_point_backward_is_finite(self):
        logits = torch.tensor([[[0., 1., -1.]], [[1., 0., -1.]]], requires_grad=True)
        result = loss_components(logits, torch.tensor([1, 1]), torch.tensor([2, 0]), 6.0)
        self.assertEqual(result["ranking_loss"].item(), 0)
        result["loss"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_negative_lambda_is_rejected(self):
        with self.assertRaises(ValueError):
            loss_components(torch.zeros(1, 1, 2), torch.tensor([1]), torch.tensor([0]), -1)


if __name__ == "__main__":
    unittest.main()
