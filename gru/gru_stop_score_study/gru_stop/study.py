"""Run the shared B0-B4 score study on frozen GRU prediction traces.

The feature builder, ScoreHead, train_head, AGC, metrics, AUROC and bootstrap
are imported unchanged from the user-provided reference implementation.
This adapter adds input checks, durable head/policy checkpoints and reports.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"train": 1_400_000, "valid": 50_000, "test": 50_000}
FRACTIONS = np.arange(1, 11, dtype=np.float64) / 10
CLASSES = ["cat", "dog", "rabbit", "elephant", "fish", "car", "bus", "bicycle", "airplane", "train",
           "chair", "table", "clock", "cup", "umbrella", "tree", "flower", "mushroom", "cloud", "mountain"]
CONDITIONS = {"B1": ("correctness", False), "B2": ("correctness", True),
              "B3": ("harmful", False), "B4": ("harmful", True)}
ARRAYS = ("logits", "labels", "indices", "lengths", "n_obs", "fractions")


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(_plain(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _resolve(path):
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def load_config(path):
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    cfg = copy.deepcopy(cfg)
    cfg["partitions"] = str(_resolve(cfg["partitions"]))
    cfg["out_dir"] = str(_resolve(cfg["out_dir"]))
    for spec in cfg["traces"].values():
        if spec["format"] != "npy_dir":
            raise ValueError("GRU study requires the checked exporter npy_dir traces")
        spec["path"] = str(_resolve(spec["path"]))
    return cfg


def make_plan(cfg, device="cuda", smoke=False):
    if device not in ("cpu", "cuda") or device == "cpu" and not smoke:
        raise ValueError("Official runs require CUDA; CPU is reserved for --smoke")
    if list(np.asarray(cfg["fractions"], dtype=float)) != list(FRACTIONS):
        raise ValueError("Expected the shared ten observation fractions")
    hp, ac = cfg["heads"], cfg["agc"]
    for key in ("hidden", "epochs", "batch_size", "eval_every"):
        if int(hp[key]) < 1:
            raise ValueError(f"Invalid positive head parameter: {key}")
    if not hp.get("seeds") or len(hp["seeds"]) != len(set(hp["seeds"])):
        raise ValueError("Head seeds must be a nonempty list without duplicates")
    if not 0 < float(ac["alpha"]) < 1 or not 0 < float(ac["delta"]) < 1 or not 0 < float(ac["grid_step"]) <= 1:
        raise ValueError("Invalid AGC settings")
    if not smoke:
        expected = {"hidden": 128, "epochs": 3, "batch_size": 16384, "lr": .001,
                    "weight_decay": .0001, "eval_every": 200, "seeds": [0, 1, 2]}
        if any(hp.get(k) != v for k, v in expected.items()):
            raise ValueError("Official shared comparison must retain the reference head settings")
        if any(float(ac[k]) != v for k, v in {"alpha": .03, "delta": .01, "grid_step": .001}.items()):
            raise ValueError("Official shared comparison must retain reference AGC settings")
        if cfg["bootstrap"].get("repeats") != 2000 or cfg["bootstrap"].get("seed") != 20261123:
            raise ValueError("Official shared comparison must retain the reference paired-bootstrap settings")
    return {"name": cfg["name"], "output_dir": str(Path(cfg["out_dir"]) / cfg["name"]),
            "device": device, "smoke": bool(smoke), "backbone_retraining": False,
            "conditions": ["B0", *CONDITIONS], "head_runs": len(CONDITIONS) * len(hp["seeds"]),
            "heads": hp, "agc": ac, "partitions": cfg["partitions"], "traces": cfg["traces"],
            "official_counts": COUNTS, "all_seeds_included": True,
            "features": {"current": 52, "history": 63},
            "online_latency_measured_here": False}


def trace_signature(spec):
    path = Path(spec["path"])
    files = {name + ".npy": _sha(path / (name + ".npy")) for name in ARRAYS}
    files["manifest.json"] = _sha(path / "manifest.json")
    return {"path": str(path), "files_sha256": files}


def load_traces_checked(spec, split, smoke=False):
    path = Path(spec["path"])
    with (path / "manifest.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not (manifest.get("status") == "complete" or manifest.get("completed") is True or manifest.get("complete") is True):
        raise ValueError(f"Trace export has not completed: {path}")
    if manifest.get("classes") != CLASSES:
        raise ValueError(f"Class order mismatch: {path}")
    if bool(manifest.get("smoke_only", False)) != bool(smoke):
        raise ValueError("Formal and smoke traces must not be mixed")
    if not manifest.get("checkpoint_sha256"):
        raise ValueError("Trace manifest must identify the frozen checkpoint")
    arrays = {key: np.load(path / (key + ".npy"), mmap_mode="r", allow_pickle=False) for key in ARRAYS}
    n = len(arrays["labels"])
    if arrays["logits"].shape != (n, 10, 20) or arrays["logits"].dtype != np.float32:
        raise ValueError("Logits must be FP32 [N,10,20]")
    if not smoke and n != COUNTS[split] or smoke and not 0 < n <= COUNTS[split]:
        raise ValueError(f"Unexpected {split} sample count: {n}")
    for name in ("labels", "indices", "lengths"):
        if arrays[name].shape != (n,) or not np.issubdtype(arrays[name].dtype, np.integer):
            raise ValueError(f"Invalid {name} array")
    indices, labels, lengths = arrays["indices"], arrays["labels"], arrays["lengths"]
    if np.any(indices < 0) or np.any(indices >= COUNTS[split]) or len(np.unique(indices)) != n:
        raise ValueError("Original split indices must be unique and in range")
    if not np.all(indices[:-1] < indices[1:]):
        raise ValueError("Trace rows must retain sorted original split order")
    if not smoke and not np.array_equal(indices, np.arange(COUNTS[split])):
        raise ValueError("Official extraction must include every original row in order")
    if not np.array_equal(labels, indices // (COUNTS[split] // 20)):
        raise ValueError("Labels do not match the official class-major original row order")
    if np.any(lengths < 1) or np.any(lengths > 200):
        raise ValueError("Invalid sketch lengths")
    if arrays["fractions"].shape != (10,) or not np.allclose(arrays["fractions"], FRACTIONS, rtol=0, atol=1e-12):
        raise ValueError("Observation fraction mismatch")
    expected = np.ceil(np.asarray(lengths)[:, None] * FRACTIONS[None, :] - 1e-9).astype(np.int64)
    expected = np.minimum(np.maximum(expected, 1), np.asarray(lengths)[:, None])
    if (arrays["n_obs"].shape != (n, 10) or not np.issubdtype(arrays["n_obs"].dtype, np.integer)
            or not np.array_equal(arrays["n_obs"], expected)):
        raise ValueError("Observed point counts do not match the benchmark fractions")
    for start in range(0, n, 65536):
        if not np.isfinite(arrays["logits"][start:start + 65536]).all():
            raise ValueError("Trace logits contain nonfinite values")
    arrays["manifest"] = manifest
    return arrays


def partition_rows(valid_indices, partition_file, smoke=False):
    with np.load(partition_file, allow_pickle=False) as bundle:
        if set(bundle.files) != {"model_selection", "screening", "calibration"}:
            raise ValueError("Unexpected shared validation partition roles")
        original = {name: np.asarray(bundle[name]) for name in bundle.files}
    expected = {"model_selection": 10_000, "screening": 20_000, "calibration": 20_000}
    for name, values in original.items():
        if values.shape != (expected[name],) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Invalid shared partition size or dtype")
    union = np.concatenate(list(original.values()))
    if not np.array_equal(np.sort(union), np.arange(50_000)):
        raise ValueError("Shared validation roles must be disjoint and cover all 50,000 original indices")
    mapping = {int(original_id): row for row, original_id in enumerate(valid_indices)}
    result = {}
    for name, values in original.items():
        if not smoke and any(int(value) not in mapping for value in values):
            raise ValueError("Official validation trace is missing a shared partition index")
        rows = np.array([mapping[int(value)] for value in values if int(value) in mapping], dtype=np.int64)
        if not len(rows):
            raise ValueError(f"Smoke validation has no examples in shared role {name}")
        result[name] = rows
    return result


def certification_status(policy, baseline=None):
    thresholds, candidates = policy["thresholds"], policy["candidate_thresholds"]
    disabled = [i for i, value in enumerate(thresholds[:-1]) if value is None]
    base_disabled = set() if baseline is None else set(baseline["disabled_observation_indices"])
    rejected = [i for i, (candidate, threshold) in enumerate(zip(candidates, thresholds))
                if candidate is not None and threshold is None]
    failures = [row["reveal_index"] for row in policy.get("testing_audit", []) if not row["accepted"]]
    return {"disabled_observation_indices": disabled,
            "retained_observation_indices": [i for i, value in enumerate(thresholds) if value is not None],
            "first_rejected_observation": failures[0] if failures else None,
            "screened_candidates_rejected": rejected,
            "extra_disabled_vs_B0": sorted(set(disabled) - base_disabled) if baseline is not None else [],
            "final_observation_forced": True,
            "interpretation": "rejected early candidates are disabled; retained later stages remain in the policy"}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save_torch(path, payload, torch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def _subset(valid, rows):
    return {"logits": np.array(valid["logits"][rows], copy=True),
            "labels": np.array(valid["labels"][rows], copy=True),
            "indices": np.array(valid["indices"][rows], copy=True),
            "fractions": FRACTIONS}


def cost_estimate(stops, n_obs, n_features=0, hidden=128):
    """Matrix-operation estimate only; never infer latency from cached scores."""
    from gru_stop.contracts import prediction_costs
    values = prediction_costs(stops, n_obs, n_features, hidden)
    score = values["score_head_macs"]
    result = {
        "convention": "1 matrix MAC = 1 reported FLOP; formula estimate, not hardware instruction count",
        "classifier_readouts_mean": float(values["classifier_readouts"].mean()),
        "score_calls_mean": float(values["score_calls"].mean()),
        "latency_measured": False,
        "excluded_operations": ["feature generation including softmax, sorting, entropy and history summaries",
                                "bias", "LayerNorm", "nonlinearities", "AGC threshold comparisons"],
    }
    for mode, model_key, points_key in (("recompute", "recompute_model_macs", "recompute_points"),
                                        ("stream_chunk", "stream_model_macs", "stream_points")):
        result[mode] = {
            "model_flops_mean": float(values[model_key].mean()),
            "score_head_flops_mean": float(score.mean()),
            "cumulative_flops_mean": float((values[model_key] + score).mean()),
            "points_mean": float(values[points_key].mean()),
        }
    return result


def run_study(cfg, device="cuda", smoke=False):
    plan = make_plan(cfg, device, smoke)
    import torch
    from qd import agc
    from qd import stop_scores as shared
    from gru_stop.report import write_reports

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; official GRU score studies must run in the GPU VM")
    torch.set_num_threads(int(cfg.get("cpu_threads", 2)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(plan["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    signatures = {name: trace_signature(spec) for name, spec in cfg["traces"].items()}
    source_sha = {p: _sha(ROOT / p) for p in ("qd/stop_scores.py", "qd/agc.py", "qd/policies.py")}
    runtime = {"torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version(),
               "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU diagnostic"}
    identity = {"config": cfg, "traces": signatures, "partitions_sha256": _sha(cfg["partitions"]),
                "source_sha256": source_sha, "adapter_sha256": _sha(__file__),
                "device": device, "runtime": runtime, "smoke": bool(smoke)}
    fingerprint = _json_hash(identity)
    state_path = out / "study_identity.json"
    if state_path.exists():
        if _read_json(state_path)["fingerprint"] != fingerprint:
            raise ValueError("Study input/config/source changed. Choose a new output name; stale heads/policies are not reused.")
    else:
        if any((out / name).exists() for name in ("heads", "policies", "results.json")):
            raise ValueError("Output has artifacts without an identity file; choose a new run name")
        save_json(state_path, {"fingerprint": fingerprint, "identity": identity})

    train = load_traces_checked(cfg["traces"]["train"], "train", smoke)
    n_train = len(train["labels"])
    if int(cfg["heads"]["epochs"] * n_train * 10 / cfg["heads"]["batch_size"]) < 1:
        raise ValueError("Head training would perform zero updates; lower the diagnostic batch size")
    valid = load_traces_checked(cfg["traces"]["valid"], "valid", smoke)
    if train["manifest"]["checkpoint_sha256"] != valid["manifest"]["checkpoint_sha256"]:
        raise ValueError("Train and validation predictions use different backbones")
    for key in ("expected_sha256", "checkpoint_sha256"):
        expected = cfg.get("adapter", {}).get(key)
        if expected and expected != valid["manifest"]["checkpoint_sha256"]:
            raise ValueError("Trace checkpoint differs from the configured frozen GRU")
    parts = partition_rows(valid["indices"], cfg["partitions"], smoke)
    save_npz(out / "validation_roles_used.npz", **{k: valid["indices"][v] for k, v in parts.items()})
    datasets = {"select": _subset(valid, parts["model_selection"]),
                "screen": _subset(valid, parts["screening"]),
                "calib": _subset(valid, parts["calibration"])}
    hp, ac = cfg["heads"], cfg["agc"]

    def calibrate(scores, key, baseline=None, head_sha256=None):
        path = out / "policies" / f"{key}.json"
        if path.exists():
            policy = _read_json(path)
            if policy.get("fingerprint") != fingerprint:
                raise ValueError("Stale policy identity")
            if policy.get("head_sha256") != head_sha256:
                raise ValueError("Policy was calibrated for different head weights")
            return policy
        pack = lambda name: {"confidence": scores[name],
                             "predictions": datasets[name]["logits"].argmax(-1),
                             "labels": datasets[name]["labels"]}
        policy = agc.calibrate(pack("screen"), pack("calib"), ac["alpha"], ac["delta"], ac["grid_step"])
        policy.update({"key": key, "fingerprint": fingerprint, "test_used_for_selection": False,
                       "head_sha256": head_sha256})
        policy["certification"] = certification_status(policy, baseline)
        save_json(path, policy)
        save_npz(out / "policies" / f"{key}_validation_scores.npz", **scores)
        return policy

    confidence = {name: torch.from_numpy(data["logits"]).float().softmax(-1).max(-1).values.numpy()
                  for name, data in datasets.items()}
    b0_policy = calibrate(confidence, "B0")
    frozen = {"B0": {"policy_path": str(out / "policies/B0.json"), "policy": b0_policy}}
    correct_train, harmful_train = shared.targets(train["logits"], train["labels"])
    train_logits = torch.tensor(np.asarray(train["logits"]), dtype=torch.float32, device=device)
    z_train = {"correctness": torch.from_numpy(correct_train).float().to(device),
               "harmful": torch.from_numpy(harmful_train).float().to(device)}
    features = {}
    for history in (False, True):
        features[history] = {"train": shared.build_features(train_logits, history),
                             **{name: shared.build_features(torch.from_numpy(data["logits"]).to(device), history)
                                for name, data in datasets.items()}}
    del train_logits
    select_targets = shared.targets(datasets["select"]["logits"], datasets["select"]["labels"])
    for cond, (target, history) in CONDITIONS.items():
        feats = features[history]
        n_features = int(feats["train"].shape[-1])
        if n_features != (63 if history else 52):
            raise ValueError("The shared feature dimensions changed")
        select_z = torch.from_numpy(select_targets[0 if target == "correctness" else 1]).float().to(device)
        for seed in hp["seeds"]:
            started = time.perf_counter()
            key = f"{cond}_seed{seed}"
            head_path = out / "heads" / f"{key}.pt"
            if not head_path.exists() and (out / "policies" / f"{key}.json").exists():
                raise ValueError("A calibrated policy exists but its selected head is missing; restore that head or choose a new run name")
            if head_path.exists():
                checkpoint = torch.load(head_path, map_location=device, weights_only=True)
                if checkpoint.get("fingerprint") != fingerprint:
                    raise ValueError("Stale head identity")
                head = shared.ScoreHead(n_features, int(hp["hidden"])).to(device)
                head.load_state_dict(checkpoint["state_dict"])
                head.eval()
                log = checkpoint["training_log"]
                print(f"Reusing head: {key}", flush=True)
            else:
                print(f"Training {key}: target={target}, features={n_features}", flush=True)
                head, log = shared.train_head(feats["train"], z_train[target], feats["select"], select_z, hp, int(seed))
                payload = {"state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                           "n_features": n_features, "hidden": int(hp["hidden"]), "condition": cond,
                           "seed": int(seed), "target": target, "history": history,
                           "fingerprint": fingerprint, "training_log": log, "heads_config": hp}
                _save_torch(head_path, payload, torch)
            with torch.no_grad():
                probabilities = {name: torch.sigmoid(head(feats[name])).cpu().numpy() for name in datasets}
            scores = probabilities if target == "correctness" else {name: 1.0-value for name, value in probabilities.items()}
            head_sha256 = _sha(head_path)
            policy = calibrate(scores, key, b0_policy["certification"], head_sha256)
            frozen[key] = {"condition": cond, "seed": int(seed), "target": target, "history": history,
                           "n_features": n_features, "hidden": int(hp["hidden"]),
                           "checkpoint_path": str(head_path), "head": log,
                           "head_sha256": head_sha256,
                           "policy_path": str(out / "policies" / f"{key}.json"), "policy": policy,
                           "seconds_this_invocation": time.perf_counter()-started}
            save_json(out / "frozen_policies_partial.json", {"fingerprint": fingerprint, "policies": frozen,
                                                             "test_used_for_selection": False})
            del head, probabilities, scores
    del features, feats, select_z, z_train, correct_train, harmful_train, select_targets, train
    if device == "cuda":
        torch.cuda.empty_cache()
    save_json(out / "frozen_policies.json", {"fingerprint": fingerprint, "policies": frozen,
                                            "all_policies_frozen": True, "test_used_for_selection": False})
    save_json(out / "selection_complete_before_test.json", {"fingerprint": fingerprint,
              "all_policies_frozen": True, "test_predictions_evaluated": False,
              "test_labels_used_for_selection": False})

    # All head/threshold choices above are fixed before loading test arrays for evaluation.
    test = load_traces_checked(cfg["traces"]["test"], "test", smoke)
    if test["manifest"]["checkpoint_sha256"] != valid["manifest"]["checkpoint_sha256"]:
        raise ValueError("Test trace uses a different frozen backbone")
    test["fractions"] = FRACTIONS
    test_features = {h: shared.build_features(torch.tensor(np.asarray(test["logits"]), device=device), h)
                     for h in (False, True)}
    correct_test, harmful_test = shared.targets(test["logits"], test["labels"])
    rows = np.arange(len(test["labels"]))
    preds = test["logits"].argmax(-1)
    b0_scores = torch.tensor(np.asarray(test["logits"])).float().softmax(-1).max(-1).values.numpy()
    b0_metrics, b0_stops = shared.evaluate_policy(b0_scores, b0_policy["thresholds"], test)

    def save_records(key, scores, stops):
        path = out / "records" / f"{key}.npz"
        save_npz(path, stop_index=stops, pred=preds[rows, stops], labels=test["labels"], indices=test["indices"],
                 scores=scores, n_obs=test["n_obs"], lengths=test["lengths"], fractions=FRACTIONS,
                 full_pred=preds[:, -1])
        return str(path)

    result = {"name": cfg["name"], "config": cfg, "fingerprint": fingerprint,
              "protocol": {"smoke": bool(smoke), "device": device, "precision": "FP32", "tf32": False,
                "all_seeds_included": True, "test_used_for_selection": False,
                "checkpoint_selection_reused_full_validation": True, "test_previously_analyzed": True,
                "formal_risk_guarantee": False, "online_latency_measured_here": False,
                "offline_cost_scope": "matrix MACs only, 1 MAC=1 FLOP; excludes feature generation, softmax, sorting, elementwise operations and threshold comparisons",
                "delta_scope": "five conditions within one model/seed; not a simultaneous guarantee over all models and seeds",
                "source_sha256": source_sha, "partition_sha256": identity["partitions_sha256"], "software": runtime},
              "n_train": int(n_train),
              "n": {**{name: len(data["labels"]) for name, data in datasets.items()}, "test": len(test["labels"])},
              "backbone_checkpoint_sha256": valid["manifest"]["checkpoint_sha256"],
              "conditions": {}, "labels": shared.LABELS,
              "fixed_0.9": shared.evaluate_policy(b0_scores, [.9]*10, test)[0]}
    result["conditions"]["B0"] = {"thresholds": b0_policy["thresholds"], "candidate_thresholds": b0_policy["candidate_thresholds"],
          "certification": b0_policy["certification"], "test": b0_metrics,
          "auroc_correctness": shared.auroc(b0_scores[:, :-1], correct_test[:, :-1]),
          "auroc_not_harmful": shared.auroc(b0_scores[:, :-1], ~harmful_test[:, :-1]),
          "cost_estimate": cost_estimate(b0_stops, test["n_obs"]),
          "records": save_records("B0", b0_scores, b0_stops), "policy_path": str(out / "policies/B0.json")}
    save_json(out / "results_partial.json", result)
    for cond, (target, history) in CONDITIONS.items():
        condition = {"target": target, "history": history, "n_features": 63 if history else 52, "runs": []}
        result["conditions"][cond] = condition
        for seed in hp["seeds"]:
            key = f"{cond}_seed{seed}"
            picked = frozen[key]
            checkpoint = torch.load(picked["checkpoint_path"], map_location=device, weights_only=True)
            head = shared.ScoreHead(picked["n_features"], picked["hidden"]).to(device)
            head.load_state_dict(checkpoint["state_dict"])
            head.eval()
            with torch.no_grad():
                score = torch.sigmoid(head(test_features[history])).cpu().numpy()
            if target == "harmful":
                score = 1.0-score
            policy = picked["policy"]
            metrics, stops = shared.evaluate_policy(score, policy["thresholds"], test)
            evaluation = {"seed": int(seed), "thresholds": policy["thresholds"],
                          "candidate_thresholds": policy["candidate_thresholds"], "certification": policy["certification"],
                          "test": metrics, "head": picked["head"],
                          "auroc_correctness": shared.auroc(score[:, :-1], correct_test[:, :-1]),
                          "auroc_not_harmful": shared.auroc(score[:, :-1], ~harmful_test[:, :-1]),
                          "vs_B0": shared.paired_bootstrap(stops, b0_stops, test, cfg["bootstrap"]["repeats"], cfg["bootstrap"]["seed"]),
                          "seconds": picked["seconds_this_invocation"], "checkpoint_path": picked["checkpoint_path"],
                          "head_sha256": picked["head_sha256"],
                          "cost_estimate": cost_estimate(stops, test["n_obs"], picked["n_features"], picked["hidden"]),
                          "records": save_records(key, score, stops), "policy_path": picked["policy_path"]}
            condition["runs"].append(evaluation)
            save_json(out / "evaluations" / f"{key}.json", evaluation)
            save_json(out / "results_partial.json", result)
            print(f"{key}: accuracy={metrics['stopping_accuracy']:.5f}, observation={metrics['mean_earliness']:.5f}", flush=True)
            del head
    result["completed"] = True
    save_json(out / "results.json", result)
    write_reports(out, result)
    print(f"COMPLETE: {out / 'summary.md'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    plan = make_plan(cfg, args.device, args.smoke)
    if args.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    import fcntl
    lock = Path(cfg["out_dir"]) / ".stop_score_heads.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another stop-score study is running; finish it first") from exc
        run_study(cfg, args.device, args.smoke)


if __name__ == "__main__":
    main()
