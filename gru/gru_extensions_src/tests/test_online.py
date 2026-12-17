"""Pure fusion checks plus optional CPU Torch checks of the online harness."""
import unittest
from types import SimpleNamespace

import numpy as np

from qd_exp.online import FusionState, _observation_lengths, evaluate_online, run_policy

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def toy_table():
    # [time, predicted class, true class]. At time 1 prediction changes to 1;
    # the earlier off-diagonal support (0.2) must still contribute.
    return np.array([
        [[0.8, 0.2], [0.1, 0.9]],
        [[0.7, 0.3], [0.4, 0.6]],
        [[0.6, 0.4], [0.3, 0.7]],
    ], dtype=np.float64)


class FusionTests(unittest.TestCase):
    def test_class_change_uses_off_diagonal_history(self):
        state = FusionState(toy_table())
        self.assertAlmostEqual(state.update(0, 0), 0.8)
        # 1-(1-P(y=1|a0=0))*(1-P(y=1|a1=1)) = 1-.8*.4
        self.assertAlmostEqual(state.update(1, 1), 0.68)
        self.assertAlmostEqual(state.update(2, 1), 0.904)

    def test_state_is_per_sketch_and_never_accepts_repeated_observation(self):
        first, second = FusionState(toy_table()), FusionState(toy_table())
        first.update(0, 0)
        first.update(1, 1)
        self.assertAlmostEqual(second.update(0, 0), 0.8)
        with self.assertRaises(ValueError):
            first.update(1, 1)

    def test_invalid_tables_and_schedule(self):
        with self.assertRaises(ValueError):
            FusionState(np.ones((3, 2, 2)))
        with self.assertRaises(ValueError):
            FusionState(np.array([[[np.nan, 0.], [0., 1.]]]))
        for schedule in ([], [1, 0], [2, 1], [1, 4], [1.5]):
            with self.assertRaises(ValueError):
                _observation_lengths(schedule, 3)
        self.assertEqual(_observation_lengths([1, 1, 2, 3], 3), [1, 1, 2, 3])


@unittest.skipIf(torch is None, "PyTorch unavailable; run online tests in the VM venv")
class OnlinePolicyTests(unittest.TestCase):
    def setUp(self):
        class ScriptedClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = SimpleNamespace(num_layers=1, hidden_size=1)
                self.encoder_calls = 0
                self.head_calls = 0

            def encode(self, x, hidden=None):
                self.encoder_calls += 1
                return x[..., :1], hidden

            def classify(self, features):
                self.head_calls += 1
                return torch.cat((features, torch.zeros_like(features)), dim=-1)

            def forward(self, x, last_only=False, hidden=None, return_hidden=False):
                features, hidden = self.encode(x, hidden)
                logits = self.classify(features[:, -1] if last_only else features)
                return (logits, hidden) if return_hidden else logits

        self.classifier = ScriptedClassifier
        self.x = torch.tensor([[[0., 0., 0.], [3., 0., 0.], [1., 0., 0.]]])

    def test_fixed_threshold_equality_crossing_and_fallback(self):
        schedule = [1, 1, 2, 3]
        for mode in ("recompute", "stream_chunk", "stream_token"):
            with self.subTest(mode=mode):
                model = self.classifier()
                equal = run_policy(model, self.x, schedule, {"type": "fixed", "threshold": 0.5}, mode)
                self.assertEqual(equal["stop_index"], 0)
                crossing = run_policy(model, self.x, schedule, {"type": "fixed", "threshold": 0.9}, mode)
                self.assertEqual(crossing["stop_index"], 2)
                self.assertEqual(crossing["n_readouts"], 2)
                self.assertEqual(crossing["policy_arithmetic_ops"], 0)
                fallback = run_policy(model, self.x, schedule, {"type": "fixed", "threshold": 1.1}, mode)
                self.assertEqual(fallback["stop_index"], 3)
                self.assertEqual(fallback["n_readouts"], 3)
                self.assertEqual(fallback["points_processed"], 6 if mode == "recompute" else 3)

    def test_ecec_duplicate_prefix_reuses_fusion_and_state_resets(self):
        # Repeating the first point must not fuse again. Rows at skipped times
        # are intentionally very confident: counting them would stop too early.
        table = np.array([
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.99, 0.01], [0.01, 0.99]],
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5]],
        ])
        spec = {"type": "ecec", "threshold": 0.8, "table": table}
        for mode in ("recompute", "stream_chunk", "stream_token"):
            model = self.classifier()
            first = run_policy(model, self.x, [1, 1, 2, 3], spec, mode)
            second = run_policy(model, self.x, [1, 1, 2, 3], spec, mode)
            self.assertEqual(first["stop_index"], 3)
            self.assertEqual(second["stop_index"], first["stop_index"])
            self.assertAlmostEqual(first["policy_score"], 0.875)
            self.assertEqual(first["policy_arithmetic_ops"], 3 * (2 * 2 + 1))
            self.assertEqual(first["n_readouts"], 3)

    def test_token_mode_uses_head_only_at_readouts(self):
        model = self.classifier()
        out = run_policy(model, self.x, [2, 2, 3], {"type": "fixed", "threshold": 1.1}, "stream_token")
        self.assertEqual(model.encoder_calls, 3)
        self.assertEqual(model.head_calls, 2)
        self.assertEqual(out["points_processed"], 3)
        self.assertEqual(out["n_readouts"], 2)

    def test_final_duplicate_is_forced_without_an_extra_model_call(self):
        model = self.classifier()
        out = run_policy(model, self.x, [1, 2, 3, 3], {"type": "fixed", "threshold": 1.1})
        self.assertEqual(out["stop_index"], 3)
        self.assertEqual(out["n_readouts"], 3)
        self.assertEqual(model.head_calls, 3)

    def test_split_evaluation_uses_batch_one_and_excludes_warmup_records(self):
        from qd_gru.data import SketchSplit
        points = self.x.repeat(2, 1, 1).to(dtype=torch.int16)
        split = SketchSplit(points, torch.tensor([3, 3]), torch.tensor([0, 1]), 1.0)
        model = self.classifier()
        spec = {"type": "fixed", "threshold": 1.1}
        result = evaluate_online(model, split, [1 / 3, 2 / 3, 1.0], spec,
                                 "stream_chunk", warmup_iters=2, progress_every=0)
        self.assertEqual(model.head_calls, 12)  # 2 warmup + 2 measured, 3 readouts each
        self.assertEqual(len(result["pred"]), 2)
        np.testing.assert_array_equal(result["stop_index"], [2, 2])
        np.testing.assert_array_equal(result["n_readouts"], [3, 3])
        np.testing.assert_array_equal(result["policy_arithmetic_ops"], [0, 0])
        self.assertTrue(np.all(result["latency"] >= 0))


if __name__ == "__main__":
    unittest.main()
