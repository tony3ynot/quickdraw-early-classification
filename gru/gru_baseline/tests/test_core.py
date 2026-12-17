"""Run with: python -m unittest discover -s tests -v

FLOPs checks also run in a Python environment without PyTorch. Neural-network
checks are explicitly skipped there, so such a run is not GPU validation.
"""
import unittest

from qd_gru.flops import cumulative_flops, flops_per_point, head_flops, prefix_flops

try:
    import torch
    from qd_gru.model import GRUClassifier
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


CONFIG = {"d_in": 3, "d_model": 256, "hidden_size": 256, "n_layers": 2, "dropout": 0.0}


class FlopsTests(unittest.TestCase):
    def test_default_formula(self):
        self.assertEqual(flops_per_point(CONFIG), 787200)
        self.assertEqual(head_flops(CONFIG, 20), 5120)
        self.assertEqual(prefix_flops(5, CONFIG, 20), 3941120)

    def test_cumulative_and_repeated_prefix(self):
        schedule = [1, 1, 2, 2, 3]
        self.assertEqual(cumulative_flops(schedule, "recompute", CONFIG, 20), 6 * 787200 + 3 * 5120)
        for mode in ("stream_chunk", "stream_token"):
            self.assertEqual(cumulative_flops(schedule, mode, CONFIG, 20), 3 * 787200 + 3 * 5120)
        self.assertEqual(cumulative_flops([], "recompute", CONFIG, 20), 0)

    def test_invalid_schedule_and_direction(self):
        for schedule in ([2, 1], [0], [1.5]):
            with self.assertRaises(ValueError):
                cumulative_flops(schedule, "recompute", CONFIG, 20)
        with self.assertRaises(ValueError):
            prefix_flops(0, CONFIG, 20)
        with self.assertRaises(ValueError):
            flops_per_point({**CONFIG, "bidirectional": True})

    def test_general_dimensions(self):
        config = {"d_in": 3, "d_model": 7, "hidden_size": 5, "n_layers": 2}
        self.assertEqual(flops_per_point(config), 3 * 7 + 3 * 5 * (7 + 5) + 3 * 5 * (5 + 5))


@unittest.skipIf(torch is None, "PyTorch is not installed; run neural checks in the VM venv")
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.model = GRUClassifier(CONFIG, 20).eval()
        self.x = torch.randn(2, 11, 3)

    def test_parameter_count(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 796180)

    def test_causality_and_padding(self):
        with torch.inference_mode():
            original = self.model(self.x)
            changed = self.x.clone()
            changed[:, 5:] = torch.randn_like(changed[:, 5:]) * 20
            torch.testing.assert_close(original[:, :5], self.model(changed)[:, :5], atol=1e-6, rtol=1e-5)
            padded = torch.cat([self.x, torch.zeros(2, 9, 3)], dim=1)
            torch.testing.assert_close(original, self.model(padded)[:, :11], atol=1e-6, rtol=1e-5)

    def test_chunk_and_token_equivalence_and_reset(self):
        with torch.inference_mode():
            full, full_state = self.model(self.x, return_hidden=True)
            state = self.model.initial_hidden(batch_size=2)
            chunks = []
            for start, stop in ((0, 2), (2, 6), (6, 11)):
                logits, state = self.model(self.x[:, start:stop], hidden=state, return_hidden=True)
                chunks.append(logits)
            torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(state, full_state, atol=2e-6, rtol=1e-5)
            state = None
            tokens = []
            for point in self.x.split(1, dim=1):
                features, state = self.model.encode(point, state)
                tokens.append(self.model.classify(features))
            torch.testing.assert_close(torch.cat(tokens, dim=1), full, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(self.model(self.x, last_only=True), full[:, -1], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(self.model(self.x), full, atol=1e-6, rtol=1e-5)

    def test_training_backward_and_masked_loss(self):
        from qd_gru.train import dense_cross_entropy
        model = self.model.train()
        logits = model(self.x)
        lengths = torch.tensor([11, 6])
        mask = torch.arange(11)[None, :] < lengths[:, None]
        labels = torch.tensor([3, 8])[:, None].expand(2, 11)
        loss = dense_cross_entropy(logits, lengths, torch.tensor([3, 8]))
        expected = torch.nn.functional.cross_entropy(logits[mask].float(), labels[mask])
        torch.testing.assert_close(loss, expected)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.gru.weight_hh_l0.grad)
        self.assertGreater(float(model.gru.weight_hh_l0.grad.abs().sum()), 0)
        with torch.no_grad():
            perturbed = logits.detach().clone()
            perturbed[~mask] += 1000 * torch.randn_like(perturbed[~mask])
            other_loss = dense_cross_entropy(perturbed, lengths, torch.tensor([3, 8]))
        torch.testing.assert_close(loss.detach(), other_loss)


@unittest.skipIf(torch is None, "PyTorch is not installed; run stop-policy checks in the VM venv")
class StopPolicyTests(unittest.TestCase):
    def test_threshold_equality_first_crossing_fallback_and_duplicates(self):
        from types import SimpleNamespace
        from qd_gru.evaluate import run_policy

        class ScriptedClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = SimpleNamespace(num_layers=1, hidden_size=1)
                self.calls = 0

            def forward(self, x, last_only=False, hidden=None, return_hidden=False):
                self.calls += 1
                score = x[:, -1, 0]
                logits = torch.stack((score, torch.zeros_like(score)), dim=-1)
                return (logits, hidden) if return_hidden else logits

        x = torch.tensor([[[0., 0., 0.], [3., 0., 0.], [1., 0., 0.]]])
        for mode in ("recompute", "stream_chunk"):
            equal = ScriptedClassifier()
            result = run_policy(equal, x, [1, 1, 2, 3], threshold=0.5, mode=mode)
            self.assertEqual(result["stop_index"], 0)  # >=, including equality
            self.assertEqual(equal.calls, 1)
            crossing = ScriptedClassifier()
            result = run_policy(crossing, x, [1, 1, 2, 3], threshold=0.9, mode=mode)
            self.assertEqual(result["stop_index"], 2)
            self.assertEqual(result["observed_points"], 2)
            self.assertEqual(result["n_readouts"], 2)  # duplicate 1 was reused
            self.assertEqual(crossing.calls, 2)
            fallback = ScriptedClassifier()
            result = run_policy(fallback, x, [1, 1, 2, 3], threshold=1., mode=mode)
            self.assertEqual(result["stop_index"], 3)
            self.assertEqual(result["n_readouts"], 3)
            self.assertEqual(result["points_processed"], 6 if mode == "recompute" else 3)


if __name__ == "__main__":
    unittest.main()
