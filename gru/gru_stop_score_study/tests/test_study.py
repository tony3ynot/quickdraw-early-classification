"""Input contracts and CPU diagnostic integration for the GRU B0-B4 adapter."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gru_stop import study


HAS_TORCH = importlib.util.find_spec("torch") is not None
SHARED = study.ROOT / "data_splits/validation_partitions.npz"


def config(root):
    return {"name": "fixture", "out_dir": str(root / "results"), "fractions": study.FRACTIONS.tolist(),
            "traces": {s: {"format": "npy_dir", "path": str(root / s)} for s in study.COUNTS},
            "partitions": str(SHARED),
            "heads": {"hidden": 128, "epochs": 3, "batch_size": 16384, "lr": .001,
                      "weight_decay": .0001, "eval_every": 200, "seeds": [0, 1, 2]},
            "agc": {"alpha": .03, "delta": .01, "grid_step": .001},
            "bootstrap": {"repeats": 2000, "seed": 20261123}}


def write_trace(root, split, indices, seed=0):
    path = root / split
    path.mkdir()
    indices = np.sort(np.asarray(indices, dtype=np.int64))
    labels = indices // (study.COUNTS[split] // 20)
    n = len(indices)
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 10, 20)).astype(np.float32)
    for row, label in enumerate(labels):
        logits[row, :, label] += 2
        logits[row, -1, label] += 3
    lengths = rng.integers(8, 185, n, dtype=np.int64)
    points = np.ceil(lengths[:, None] * study.FRACTIONS - 1e-9).astype(np.int64)
    points = np.maximum(points, 1)
    for name, value in {"logits": logits, "labels": labels, "indices": indices,
                        "lengths": lengths, "n_obs": points, "fractions": study.FRACTIONS}.items():
        np.save(path / (name + ".npy"), value)
    (path / "manifest.json").write_text(json.dumps({"status": "complete", "classes": study.CLASSES,
                "smoke_only": True, "checkpoint_sha256": "frozen-fixture-sha"}))
    return {"format": "npy_dir", "path": str(path)}


class StudyContractTests(unittest.TestCase):
    def test_plan_uses_reference_conditions_and_rejects_formal_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = config(Path(td))
            plan = study.make_plan(cfg)
            self.assertEqual(plan["head_runs"], 12)
            self.assertEqual(plan["features"], {"current": 52, "history": 63})
            self.assertFalse(plan["backbone_retraining"])
            with self.assertRaises(ValueError):
                study.make_plan(cfg, device="cpu")
            cfg["heads"]["seeds"] = [0]
            with self.assertRaises(ValueError):
                study.make_plan(cfg)
            self.assertEqual(study.make_plan(cfg, device="cpu", smoke=True)["head_runs"], 4)

    def test_shared_partitions_preserve_original_row_mapping(self):
        with np.load(SHARED) as bundle:
            original = {k: bundle[k] for k in bundle.files}
        rows = study.partition_rows(np.arange(50_000), SHARED)
        for key in rows:
            np.testing.assert_array_equal(rows[key], original[key])
        chosen = np.sort(np.concatenate([v[:3] for v in original.values()]))
        small = study.partition_rows(chosen, SHARED, smoke=True)
        for name, mapped in small.items():
            np.testing.assert_array_equal(chosen[mapped], original[name][:3])

    def test_overlapping_partition_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with np.load(SHARED) as bundle:
                parts = {k: bundle[k].copy() for k in bundle.files}
            parts["calibration"][0] = parts["screening"][0]
            p = Path(td) / "bad.npz"
            np.savez(p, **parts)
            with self.assertRaises(ValueError):
                study.partition_rows(np.arange(50_000), p)

    def test_trace_order_and_observation_contract(self):
        with tempfile.TemporaryDirectory() as td:
            spec = write_trace(Path(td), "valid", [0, 1, 2500, 49999])
            data = study.load_traces_checked(spec, "valid", smoke=True)
            self.assertEqual(data["logits"].shape, (4, 10, 20))
            with self.assertRaises(ValueError):
                study.load_traces_checked(spec, "valid", smoke=False)
            p = Path(spec["path"]) / "n_obs.npy"
            counts = np.load(p).copy()
            counts[0, 0] += 1
            np.save(p, counts)
            with self.assertRaises(ValueError):
                study.load_traces_checked(spec, "valid", smoke=True)

    def test_changed_trace_content_changes_resume_signature(self):
        with tempfile.TemporaryDirectory() as td:
            spec = write_trace(Path(td), "test", [0, 2500, 5000])
            first = study.trace_signature(spec)
            p = Path(spec["path"]) / "logits.npy"
            a = np.load(p).copy()
            a[0, 0, 0] += .1
            np.save(p, a)
            self.assertNotEqual(first, study.trace_signature(spec))

    def test_rejected_stage_does_not_discard_retained_policy(self):
        policy = {"thresholds": [None, None, .8, .7, .6, .5, .4, .3, .2, 0.],
                  "candidate_thresholds": [.9, .9, .8, .7, .6, .5, .4, .3, .2, 0.],
                  "testing_audit": [{"reveal_index": 2, "accepted": True},
                                    {"reveal_index": 1, "accepted": False}]}
        status = study.certification_status(policy)
        self.assertEqual(status["first_rejected_observation"], 1)
        self.assertEqual(status["disabled_observation_indices"], [0, 1])
        self.assertIn(2, status["retained_observation_indices"])
        self.assertNotIn("certification_failed", status)

    def test_offline_cost_counts_nominal_head_calls_and_never_latency(self):
        stopped = np.array([1])
        observed = np.array([[1, 1]])
        learned = study.cost_estimate(stopped, observed, 52, 128)
        baseline = study.cost_estimate(stopped, observed)
        self.assertEqual(learned["classifier_readouts_mean"], 1)
        self.assertEqual(learned["score_calls_mean"], 2)
        self.assertEqual(learned["recompute"]["model_flops_mean"], 787200 + 5120)
        self.assertEqual(learned["stream_chunk"]["score_head_flops_mean"], 2*(52*128 + 128*128 + 128))
        self.assertEqual(baseline["score_calls_mean"], 0)
        self.assertFalse(learned["latency_measured"])
        self.assertNotIn("cumulative_latency_ms", learned)


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for the CPU integration smoke")
class StudyIntegrationTests(unittest.TestCase):
    def test_cpu_smoke_freezes_policies_before_test_and_reuses_heads(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = config(root)
            cfg["heads"].update({"hidden": 8, "epochs": 1, "batch_size": 64,
                                 "eval_every": 5, "seeds": [0]})
            cfg["agc"]["grid_step"] = .5
            cfg["bootstrap"]["repeats"] = 4
            cfg["traces"]["train"] = write_trace(root, "train", np.arange(0, 1_400_000, 43750))
            with np.load(SHARED) as bundle:
                valid_ids = np.concatenate([bundle[k][:40] for k in bundle.files])
            cfg["traces"]["valid"] = write_trace(root, "valid", valid_ids)
            cfg["traces"]["test"] = write_trace(root, "test", np.arange(0, 50_000, 2500))
            out = Path(cfg["out_dir"]) / cfg["name"]
            original_loader = study.load_traces_checked

            def checked_loader(spec, split, smoke=False):
                if split == "test":
                    frozen = json.loads((out / "frozen_policies.json").read_text())
                    self.assertTrue(frozen["all_policies_frozen"])
                    self.assertEqual(len(frozen["policies"]), 5)
                return original_loader(spec, split, smoke)

            with patch.object(study, "load_traces_checked", side_effect=checked_loader):
                result = study.run_study(cfg, device="cpu", smoke=True)
            self.assertTrue(result["completed"])
            self.assertEqual(set(result["conditions"]), {"B0", "B1", "B2", "B3", "B4"})
            self.assertTrue((out / "summary.md").is_file())
            head_hashes = {p.name: study._sha(p) for p in (out / "heads").glob("*.pt")}
            again = study.run_study(cfg, device="cpu", smoke=True)
            self.assertEqual(head_hashes, {p.name: study._sha(p) for p in (out / "heads").glob("*.pt")})
            for cond in ("B1", "B2", "B3", "B4"):
                self.assertEqual(result["conditions"][cond]["runs"][0]["test"],
                                 again["conditions"][cond]["runs"][0]["test"])
            changed = copy.deepcopy(cfg)
            changed["heads"]["hidden"] = 9
            with self.assertRaises(ValueError):
                study.run_study(changed, device="cpu", smoke=True)


if __name__ == "__main__":
    unittest.main()
