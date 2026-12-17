"""Pure NumPy cache identity/serialization tests; GPU extraction tested by smoke."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from qd_exp.cache import (_array_sha256, _load_prediction_cache, _metadata,
                          _prefix_lengths_numpy, _save_prediction_cache,
                          file_sha256, prepare_predictions, save_json_atomic)


class PredictionCacheContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / "checkpoint.pt"
        self.checkpoint.write_bytes(b"test checkpoint bytes, not a torch pickle")
        self.split = SimpleNamespace(
            points=np.arange(3 * 5 * 3, dtype=np.int16).reshape(3, 5, 3),
            labels=np.array([0, 1, 0]), lengths=np.array([1, 3, 5]), scale=50.84,
        )
        self.fractions = [0.1, 0.5, 1.0]
        self.indices = np.arange(3, dtype=np.int64)
        self.metadata = _metadata(self.split, self.fractions, self.checkpoint,
                                  ["cat", "dog"], 1, "cpu", self.indices)
        probabilities = np.full((3, 3, 2), 0.5, dtype=np.float32)
        self.arrays = {"probabilities": probabilities,
                       "logits": np.zeros((3, 3, 2), dtype=np.float32),
                       "labels": self.split.labels.copy(),
                       "lengths": self.split.lengths.copy(),
                       "prefix_lengths": _prefix_lengths_numpy(self.split.lengths, self.fractions),
                       "indices": self.indices.copy()}

    def tearDown(self):
        self.temporary.cleanup()

    def test_checkpoint_byte_hash_and_json_atomic(self):
        self.assertEqual(file_sha256(self.checkpoint),
                         hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        output = self.root / "nested" / "metadata.json"
        save_json_atomic(output, {"hello": "안녕", "number": 3})
        self.assertEqual(json.loads(output.read_text()), {"hello": "안녕", "number": 3})
        with self.assertRaises(ValueError):
            save_json_atomic(output, {"invalid": float("nan")})
        self.assertEqual(json.loads(output.read_text())["number"], 3)
        self.assertFalse(list(output.parent.glob("*.tmp")))

    def test_round_trip_no_pickle_and_duplicate_prefixes(self):
        path = self.root / "prefixes.npz"
        _save_prediction_cache(path, self.arrays, self.metadata)
        actual = _load_prediction_cache(path, self.metadata)
        self.assertEqual(actual["metadata"], self.metadata)
        for key, array in self.arrays.items():
            np.testing.assert_array_equal(actual[key], array)
        self.assertEqual(actual["prefix_lengths"][0].tolist(), [1, 1, 1])
        self.assertEqual(actual["prefix_lengths"][1].tolist(), [1, 2, 3])
        with np.load(path, allow_pickle=False) as data:
            self.assertNotEqual(data["metadata_json"].dtype.kind, "O")

    def test_stale_checkpoint_class_order_precision_or_split_rejected(self):
        path = self.root / "prefixes.npz"
        _save_prediction_cache(path, self.arrays, self.metadata)
        changes = ({"checkpoint_sha256": "a" * 64}, {"classes": ["dog", "cat"]},
                   {"batch_size": 512}, {"precision": "bfloat16"},
                   {"fractions": [0.2, 0.5, 1.0]}, {"smoke_only": True})
        for change in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "identity mismatch"):
                _load_prediction_cache(path, {**self.metadata, **change})

    def test_data_mutations_change_identity(self):
        before = self.metadata["data_identity"]
        self.split.points[0, 0, 0] += 1
        after = _metadata(self.split, self.fractions, self.checkpoint,
                          ["cat", "dog"], 1, "cpu", self.indices)["data_identity"]
        self.assertNotEqual(before["sampled_raw_points_sha256"], after["sampled_raw_points_sha256"])
        self.split.labels[0] = 1
        after_labels = _metadata(self.split, self.fractions, self.checkpoint,
                                 ["cat", "dog"], 1, "cpu", self.indices)["data_identity"]
        self.assertNotEqual(before["labels_sha256"], after_labels["labels_sha256"])

    def test_corrupt_predictions_never_written(self):
        path = self.root / "bad.npz"
        broken = {**self.arrays, "probabilities": self.arrays["probabilities"].copy()}
        broken["probabilities"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            _save_prediction_cache(path, broken, self.metadata)
        self.assertFalse(path.exists())
        broken = {**self.arrays, "prefix_lengths": self.arrays["prefix_lengths"].copy()}
        broken["prefix_lengths"][0, 0] = 0
        with self.assertRaises(ValueError):
            _save_prediction_cache(path, broken, self.metadata)

    def test_invalid_fractions_and_class_order_fail_early(self):
        for fractions in ([0.0, 1.0], [0.5, 0.5, 1.0], [0.1, 0.9], [0.1, float("nan"), 1.]):
            with self.assertRaises(ValueError):
                _metadata(self.split, fractions, self.checkpoint,
                          ["cat", "dog"], 1, "cpu", self.indices)
        with self.assertRaises(ValueError):
            _metadata(self.split, self.fractions, self.checkpoint,
                      ["cat", "cat"], 1, "cpu", self.indices)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,
                     "PyTorch unavailable; run CPU extraction checks in the VM venv")
class TorchPredictionCacheTests(unittest.TestCase):
    def test_cached_predictions_equal_separately_executed_prefixes(self):
        import torch
        from qd_gru.data import SketchSplit
        from qd_gru.model import GRUClassifier

        torch.manual_seed(9)
        model = GRUClassifier({"d_model": 4, "hidden_size": 4, "n_layers": 2}, 2).eval()
        split = SketchSplit(points=torch.arange(3 * 5 * 3).reshape(3, 5, 3).short(),
                            labels=torch.tensor([0, 1, 0]), lengths=torch.tensor([1, 3, 5]),
                            scale=2.5)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            checkpoint = root / "identity.pt"
            checkpoint.write_bytes(b"identity only; this test directly passes its tiny model")
            cached = prepare_predictions(model, split, [0.1, 0.5, 1.], checkpoint,
                                         root / "predictions.npz", ["cat", "dog"],
                                         batch_size=2, device="cpu", limit=2, seed=2)
            with torch.inference_mode():
                for row, original_index in enumerate(cached["indices"]):
                    x, _, _ = split.batch(torch.tensor([int(original_index)]))
                    for k, count in enumerate(cached["prefix_lengths"][row]):
                        expected = model(x[:, :int(count)], last_only=True)[0].numpy()
                        np.testing.assert_allclose(cached["logits"][row, k], expected,
                                                   atol=2e-6, rtol=1e-5)
            # A hit must not execute or even access the passed model.
            reused = prepare_predictions(None, split, [0.1, 0.5, 1.], checkpoint,
                                         root / "predictions.npz", ["cat", "dog"],
                                         batch_size=2, device="cpu", limit=2, seed=2)
            np.testing.assert_array_equal(reused["probabilities"], cached["probabilities"])
            checkpoint.write_bytes(b"different checkpoint")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                prepare_predictions(None, split, [0.1, 0.5, 1.], checkpoint,
                                    root / "predictions.npz", ["cat", "dog"],
                                    batch_size=2, device="cpu", limit=2, seed=2)


if __name__ == "__main__":
    unittest.main()
