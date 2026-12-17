"""Synthetic report tests: these values are fixtures, never real model results."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from qd_exp.report import kakao_summary, markdown_report, write_report


def fixture():
    curve = {
        "fractions": [.1, 1.0], "accuracy_by_fraction": [.4, .95],
        "mean_confidence_by_fraction": [.5, .95], "ece15_by_fraction": [.1, .03],
        "final_accuracy": .95, "margin_monotonic_violation_rate": .2,
        "prediction_change_rate": .3,
    }
    summary = {
        "n_sketches": 20, "stopping_accuracy": .92, "mean_earliness": .5,
        "full_accuracy": .95, "harmful_gap": .04,
        "max_cumulative_conditional_harmful_gap": .06,
        "cumulative_flops_mean": 22000205., "model_cumulative_flops_mean": 22000000.,
        "policy_arithmetic_ops_mean": 205.,
        "cumulative_latency_ms": {"mean": 3.146, "median": 2.8, "p95": 6.4},
        "stop_distribution": [
            {"fraction": .1, "share": .4, "cumulative_conditional_harmful_gap": None},
            {"fraction": 1.0, "share": .6, "cumulative_conditional_harmful_gap": .04},
        ],
    }
    conditions = []
    for j, (model, policy) in enumerate([("baseline", "fixed"), ("baseline", "ecec"),
                                         ("ranking", "fixed"), ("ranking", "ecec")]):
        value = copy.deepcopy(summary)
        value["stopping_accuracy"] += j * .001
        value["mean_earliness"] -= j * .01
        conditions.append({
            "id": f"G{j}", "name": f"{model} + {policy}", "model_label": model,
            "policy": {"type": policy, "threshold": .9}, "curves": copy.deepcopy(curve),
            "offline": value, "online": {"recompute": value, "stream_chunk": value},
            "tradeoff": [{"threshold": .5, "stopping_accuracy": .8, "mean_earliness": .4},
                         {"threshold": .95, "stopping_accuracy": .94, "mean_earliness": .7}],
        })
    return {
        "protocol": {"kind": "ranking", "device": "cuda", "smoke": False, "fractions": [.1, 1.]},
        "models": {"baseline": {"n_params": 796180, "epoch": 18, "checkpoint": "baseline.pt"},
                   "ranking": {"n_params": 796180, "epoch": 22, "checkpoint": "ranking.pt"}},
        "selection": {"alpha": .8, "fit_samples": 20000, "tune_samples": 20000, "audit_samples": 10000},
        "conditions": conditions,
    }


class ReportTests(unittest.TestCase):
    def test_main_metrics_and_deltas_are_rendered(self):
        result = fixture()
        md = markdown_report(result)
        self.assertIn("92.00%", md)
        self.assertIn("50.00%", md)
        self.assertIn("3.146 ms", md)
        self.assertIn("+0.100%p", md)
        self.assertIn("-1.000%p", md)
        self.assertIn("모델 행렬 MAC만", md)
        self.assertIn("보장된 정답 확률", md)
        self.assertEqual(md.count("### baseline"), 1)
        self.assertEqual(md.count("### ranking"), 1)
        self.assertNotIn("진단 결과 —", md)

    def test_offline_is_not_presented_as_measured_latency(self):
        result = fixture()
        for item in result["conditions"]:
            item["online"] = {}
        md = markdown_report(result)
        message = kakao_summary(result)
        self.assertIn("실측 온라인 latency가 없습니다", md)
        self.assertNotIn("3.146 ms", md)
        self.assertIn("온라인 FLOPs/latency 미측정", message)

    def test_smoke_cpu_and_limited_runs_have_diagnostic_banner(self):
        for change in ({"smoke": True}, {"device": "cpu"}, {"test_limit": 32}, {"full_split": False}):
            result = fixture()
            result["protocol"].update(change)
            self.assertIn("진단 결과 —", markdown_report(result))
            self.assertIn("진단 전용", kakao_summary(result))

    def test_json_is_finite_and_input_not_mutated_without_matplotlib(self):
        result = fixture()
        result["selection"]["nan_diagnostic"] = float("nan")
        result["selection"]["numpy_diagnostic"] = np.float64(.8)
        with tempfile.TemporaryDirectory() as td:
            with patch("qd_exp.report._plot_figures", return_value=([], "matplotlib unavailable")):
                paths = write_report(td, result)
            saved = json.loads(Path(paths["json"]).read_text())
            self.assertIsNone(saved["selection"]["nan_diagnostic"])
            self.assertEqual(saved["artifacts"]["plots_skipped"], "matplotlib unavailable")
            self.assertNotIn("NaN", Path(paths["json"]).read_text())
            self.assertTrue(Path(paths["markdown"]).exists())
            self.assertTrue(Path(paths["kakao"]).exists())
            self.assertNotIn("artifacts", result)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib optional")
    def test_four_synthetic_figures_and_reports(self):
        result = fixture()
        with tempfile.TemporaryDirectory() as td:
            paths = write_report(td, result)
            self.assertEqual(len(paths["figures"]), 4)
            self.assertTrue(all(Path(p).stat().st_size > 1000 for p in paths["figures"]))
            saved = json.loads(Path(paths["json"]).read_text())
            self.assertIsNone(saved["artifacts"]["plots_skipped"])


if __name__ == "__main__":
    unittest.main()
