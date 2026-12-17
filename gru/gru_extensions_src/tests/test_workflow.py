"""Workflow path/selection/archive integration, without training or PyTorch."""
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from qd_exp.pack_results import pack_results
from qd_exp.workflow import load_experiment_config, train_and_select


class WorkflowTests(unittest.TestCase):
    def configuration(self, root):
        return {"run_name": "gru2_20cls_rank_lam6", "seed": 0,
                "data": {"raw_dir": "~/data/quickdraw/sketchrnn", "cache_dir": "~/data/quickdraw/cache"},
                "train": {"out_dir": str(root / "runs"), "epochs": 30, "ranking_lambda": 6.},
                "experiment": {"output_dir": str(root / "comparison"),
                               "baseline_checkpoint": str(root / "baseline.pt"),
                               "ranking_lambdas": [1., 3., 6.]}}

    def test_configs_expand_paths_and_keep_loss_settings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(self.configuration(root)))
            cfg = load_experiment_config(path)
            self.assertTrue(Path(cfg["data"]["cache_dir"]).is_absolute())
            self.assertEqual(cfg["train"]["ranking_lambda"], 6.)

    def simulate_training(self, command, check):
        self.assertTrue(check)
        self.assertNotIn("qd_gru.evaluate", command)
        cfg = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())
        name = command[command.index("--run-name") + 1] if "--run-name" in command else cfg["run_name"]
        run = Path(cfg["train"]["out_dir"]) / name
        run.mkdir(parents=True)
        smoke = "--max-steps" in command
        (run / ("smoke_last.pt" if smoke else "best.pt")).write_bytes(b"checkpoint path fixture")
        value = cfg["train"]["ranking_lambda"]
        summary = {"completed": not smoke, "best_val_mean_acc": None if smoke else (0.8 if value in (1., 3.) else .7),
                   "best_epoch": 0 if smoke else 18, "train_seconds": 2.}
        (run / "train_summary.json").write_text(json.dumps(summary))

    def test_sweep_selects_validation_best_and_smaller_lambda_tie(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = SimpleNamespace(sweep=True, smoke=False, lambdas=None, device="cpu", smoke_steps=20)
            with patch("qd_exp.workflow.subprocess.run", side_effect=self.simulate_training) as execute:
                checkpoint, selection = train_and_select(self.configuration(root), root, args)
            self.assertEqual(execute.call_count, 3)
            self.assertEqual(selection["selected"]["lambda"], 1.)
            self.assertTrue(checkpoint.name == "best.pt" and checkpoint.is_file())
            self.assertFalse(selection["test_used_for_selection"])

    def test_smoke_override_matches_diagnostic_checkpoint_and_omits_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = SimpleNamespace(sweep=False, smoke=True, lambdas=None, device="cpu", smoke_steps=20)
            with patch("qd_exp.workflow.subprocess.run", side_effect=self.simulate_training) as execute:
                checkpoint, selection = train_and_select(self.configuration(root), root, args)
            self.assertEqual(checkpoint.name, "smoke_last.pt")
            self.assertIn("_trial", str(checkpoint))
            self.assertNotIn("--resume", execute.call_args.args[0])
            self.assertFalse(selection["selected"]["completed"])

    def test_download_archive_excludes_prediction_cache_and_includes_selected_weights(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            report = root / "comparison"
            report.mkdir()
            (report / "prediction_cache").mkdir()
            (report / "prediction_cache" / "large.npz").write_bytes(b"recomputable")
            model = root / "model"
            model.mkdir()
            (model / "best.pt").write_bytes(b"chosen weights")
            (report / "comparison.json").write_text(json.dumps({"models": {"ranking": {"checkpoint": str(model / "best.pt")}}}))
            (report / "comparison.md").write_text("measured results")
            archive = pack_results(report, root / "download.tar.gz")
            with tarfile.open(archive) as tar:
                names = tar.getnames()
                self.assertIn("comparison/comparison.md", names)
                self.assertIn("checkpoints/ranking/best.pt", names)
                self.assertFalse(any("prediction_cache" in name for name in names))
            with self.assertRaises(ValueError):
                pack_results(report, report / "nested.tar.gz")


if __name__ == "__main__":
    unittest.main()
