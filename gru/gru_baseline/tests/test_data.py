"""Small local .npz fixtures: no download, no GPU, no official data needed."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from qd_gru.data import build_cache, load_meta, validate_cache
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Run data integration tests in the VM venv with PyTorch")
class DataContractTests(unittest.TestCase):
    def test_train_only_scale_split_labels_padding_and_cache_reuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "raw"
            raw.mkdir()
            train_coordinates = []
            for cidx, name in enumerate(["cat", "dog"]):
                groups = {}
                for split, count in [("train", 4), ("valid", 2), ("test", 2)]:
                    group = np.empty(count, dtype=object)
                    for i in range(count):
                        length = i + 1 if split == "train" else i + 4
                        coord = 2 + cidx + i if split == "train" else 1000 + cidx + i
                        sketch = np.zeros((length, 3), dtype=np.int16)
                        sketch[:, 0], sketch[:, 1] = coord, coord + 2
                        sketch[-1, 2] = 1
                        group[i] = sketch
                        if split == "train":
                            train_coordinates.append(sketch[:4, :2].reshape(-1))
                    groups[split] = group
                np.savez(raw / f"{name}.npz", **groups)
            cfg = {"classes": ["cat", "dog"], "max_len": 4,
                   "raw_dir": str(raw), "cache_dir": str(root / "cache"),
                   "validate_official_counts": False}
            cache = build_cache(cfg)
            meta = load_meta(cache)
            expected = np.concatenate(train_coordinates).std(dtype=np.float64)
            self.assertTrue(math.isclose(meta["scale"], expected, rel_tol=1e-14))
            self.assertEqual(meta["truncated"], {"train": 0, "valid": 2, "test": 2})
            self.assertEqual(meta["counts"]["cat"], {"train": 4, "valid": 2, "test": 2})
            self.assertEqual(np.load(cache / "train_labels.npy").tolist(), [0] * 4 + [1] * 4)
            points = np.load(cache / "train_points.npy")
            lengths = np.load(cache / "train_lengths.npy")
            self.assertTrue(all(not points[i, n:].any() for i, n in enumerate(lengths)))
            self.assertEqual(build_cache(cfg), cache)
            with self.assertRaises(ValueError):
                validate_cache(cache, {**cfg, "validate_official_counts": True})


if __name__ == "__main__":
    unittest.main()
