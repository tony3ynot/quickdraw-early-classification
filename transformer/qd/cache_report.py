"""Read and independently check a completed paired cache measurement."""
import json

import numpy as np


def load_cache_result(output, checkpoint_hash):
    folder = output / "cache_eval"
    if not (folder / "eval_cache_test.COMPLETED").exists():
        return None
    result = json.loads((folder / "eval_cache_test.json").read_text(encoding="utf-8"))
    raw = np.load(folder / "eval_cache_test.npz", allow_pickle=False)
    assert result["info"]["checkpoint_sha256"] == checkpoint_hash
    assert result["info"]["gpu"] == "NVIDIA L4"
    assert result["info"]["n_sketches"] == len(raw["labels"]) == 50000
    assert result["info"]["batch_size"] == 1 and result["info"]["precision"] == "fp32"
    np.testing.assert_array_equal(np.sort(raw["indices"]), np.arange(50000))
    observations = (raw["lengths"][:, None] * np.arange(1, 11) + 9) // 10
    previous = np.concatenate((np.zeros((len(observations), 1), dtype=np.int64), observations[:, :-1]), axis=1)
    new_points = observations - previous
    fractions = raw["fractions"]
    for mode in ("recompute", "cache"):
        stop = raw[f"{mode}_stop_index"]
        executed = (np.arange(10)[None, :] <= stop[:, None]) & (new_points > 0)
        if mode == "cache":
            per_call = 786816 * new_points + 1024 * new_points * observations + 2560
            points_processed = (new_points * executed).sum(axis=1)
        else:
            per_call = 786816 * observations + 1024 * observations ** 2 + 2560
            points_processed = (observations * executed).sum(axis=1)
        cost = (per_call * executed).sum(axis=1)
        np.testing.assert_array_equal(cost, raw[f"{mode}_cumulative_flops"])
        np.testing.assert_array_equal(points_processed, raw[f"{mode}_points_processed"])
        np.testing.assert_array_equal(executed.sum(axis=1), raw[f"{mode}_n_readouts"])
        summary = result["modes"][mode]
        values = (
            ((raw[f"{mode}_pred"] == raw["labels"]).mean(), summary["stopping_accuracy"]),
            (fractions[stop].mean(), summary["mean_earliness"]),
            (cost.mean(), summary["cumulative_flops_mean"]),
            (raw[f"{mode}_latency"].mean() * 1000, summary["cumulative_latency_ms"]["mean"]),
        )
        for actual, recorded in values:
            assert abs(float(actual) - recorded) < 1e-8
    result["report_audit"] = "PASS: both modes reconstructed from all 50,000 records"
    return result
