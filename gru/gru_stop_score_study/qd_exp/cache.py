"""Checkpoint- and data-bound prefix prediction caches.

Cached probabilities are for fitting policies and computing diagnostics. Their
creation time is never reported as online latency: online costs must be measured
with ``qd_exp.online``. PyTorch is imported only by functions which run a model,
so metadata/cache-contract tests also run without PyTorch.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np


SCHEMA_VERSION = 1


def file_sha256(path) -> str:
    """Fingerprint checkpoint bytes, independently of the checkpoint filename."""
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json_atomic(path, payload) -> None:
    """Write finite, UTF-8 JSON without exposing a partially written file."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _array_sha256(array) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(json.dumps({"shape": list(array.shape), "dtype": array.dtype.str},
                             sort_keys=True).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _fractions(values) -> list[float]:
    result = [float(f) for f in values]
    if (not result or not all(math.isfinite(f) for f in result)
            or result[0] <= 0 or result[-1] > 1
            or not math.isclose(result[-1], 1.0, rel_tol=0, abs_tol=1e-12)
            or any(b <= a for a, b in zip(result, result[1:]))):
        raise ValueError("Observation fractions must increase strictly from >0 through 1.0")
    return result


def _prefix_lengths_numpy(lengths, fractions) -> np.ndarray:
    lengths = np.asarray(lengths, dtype=np.int64)
    values = np.ceil(lengths[:, None] * np.asarray(fractions)[None, :] - 1e-9).astype(np.int64)
    return np.minimum(np.maximum(values, 1), lengths[:, None])


def _split_identity(split) -> dict:
    """Fingerprint labels/lengths and 64 raw sketches, without hashing 1.5 GB.

    ``data_id`` in prepare_predictions can carry a canonical dataset/cache path
    or externally computed full data checksum. Sampling supplements the official
    cache metadata; it is not a cryptographic checksum of every point in a split.
    """
    labels = _numpy(split.labels).astype(np.int64, copy=False)
    lengths = _numpy(split.lengths).astype(np.int64, copy=False)
    n = len(labels)
    if n == 0 or lengths.shape != (n,):
        raise ValueError("Prediction split must be nonempty with one length per label")
    if labels.shape != (n,) or np.any(lengths < 1):
        raise ValueError("Invalid split labels or lengths")
    if len(split.points.shape) != 3 or split.points.shape[0] != n or split.points.shape[2] != 3:
        raise ValueError("Split points must have shape [sketches, points, 3]")
    if lengths.max() > split.points.shape[1]:
        raise ValueError("A sketch length exceeds the stored padded length")
    scale = float(split.scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid coordinate normalization scale")
    sample_indices = np.unique(np.linspace(0, n - 1, min(n, 64), dtype=np.int64))
    # A Python list indexes both a NumPy array and a CPU/CUDA torch tensor.
    sample_points = _numpy(split.points[sample_indices.tolist()])
    return {
        "n_sketches": n,
        "points_shape": list(split.points.shape),
        "scale": scale,
        "labels_sha256": _array_sha256(labels),
        "lengths_sha256": _array_sha256(lengths),
        "sampled_raw_points_sha256": _array_sha256(sample_points),
        "sampled_raw_point_rows": sample_indices.tolist(),
        "point_fingerprint_scope": "up to 64 evenly spaced sketches; official immutable cache assumed",
    }


def _metadata(split, fractions, checkpoint_path, classes, batch_size, device,
              indices, seed=0, smoke=False, data_id=None, runtime=None) -> dict:
    classes = list(classes)
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Class labels must contain at least two unique names")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    labels = _numpy(split.labels).astype(np.int64, copy=False)
    if labels.min() < 0 or labels.max() >= len(classes):
        raise ValueError("A label lies outside the supplied class order")
    # Ensure optional source identifiers can safely round-trip through JSON.
    if data_id is not None:
        data_id = json.loads(json.dumps(data_id, sort_keys=True, allow_nan=False))
    return {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "classes": classes,
        "fractions": _fractions(fractions),
        "data_identity": _split_identity(split),
        "data_id": data_id,
        "selected_indices_sha256": _array_sha256(np.asarray(indices, dtype=np.int64)),
        "n_selected": len(indices),
        "selection_seed": int(seed),
        "batch_size": int(batch_size),
        "precision": "float32",
        "tf32": False,
        "device_type": str(device).split(":")[0],
        "runtime": runtime,
        "smoke_only": bool(smoke),
        "purpose": "offline policy fitting and diagnostics; not online latency",
    }


def _validate_predictions(arrays: dict, expected_metadata: dict) -> None:
    n = int(expected_metadata["n_selected"])
    k, c = len(expected_metadata["fractions"]), len(expected_metadata["classes"])
    for name, shape in (("probabilities", (n, k, c)), ("logits", (n, k, c)),
                        ("labels", (n,)), ("lengths", (n,)),
                        ("prefix_lengths", (n, k)), ("indices", (n,))):
        if name not in arrays or arrays[name].shape != shape:
            raise ValueError(f"Prediction cache has an invalid {name} shape; expected {shape}")
    probabilities = arrays["probabilities"]
    if probabilities.dtype != np.float32 or arrays["logits"].dtype != np.float32:
        raise ValueError("Cached probabilities and logits must be float32")
    if not np.isfinite(probabilities).all() or not np.isfinite(arrays["logits"]).all():
        raise ValueError("Prediction cache contains non-finite predictions")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Prediction cache probabilities lie outside [0,1]")
    if not np.allclose(probabilities.sum(-1), 1.0, atol=2e-6, rtol=2e-6):
        raise ValueError("Prediction cache probabilities do not sum to one")
    for name in ("labels", "lengths", "prefix_lengths", "indices"):
        if not np.issubdtype(arrays[name].dtype, np.integer):
            raise ValueError(f"Cached {name} must contain integers")
    labels, lengths, indices = arrays["labels"], arrays["lengths"], arrays["indices"]
    if np.any(labels < 0) or np.any(labels >= c) or np.any(lengths < 1):
        raise ValueError("Prediction cache labels/lengths are invalid")
    if (np.any(indices < 0) or np.any(indices >= expected_metadata["data_identity"]["n_sketches"])
            or len(np.unique(indices)) != n):
        raise ValueError("Prediction cache sample indices are invalid")
    if _array_sha256(indices.astype(np.int64)) != expected_metadata["selected_indices_sha256"]:
        raise ValueError("Prediction cache selected indices differ from the requested split")
    expected_prefix = _prefix_lengths_numpy(lengths, expected_metadata["fractions"])
    if not np.array_equal(arrays["prefix_lengths"], expected_prefix):
        raise ValueError("Prediction cache prefix lengths disagree with the evaluation fractions")


def _load_prediction_cache(path, expected_metadata) -> dict:
    try:
        with np.load(path, allow_pickle=False) as bundle:
            actual_metadata = json.loads(str(bundle["metadata_json"].item()))
            if actual_metadata != expected_metadata:
                differences = [key for key in expected_metadata
                               if actual_metadata.get(key) != expected_metadata[key]]
                raise ValueError("Prediction cache identity mismatch (" + ", ".join(differences) +
                                 "). Choose a new cache filename or remove only this stale prediction cache: " + str(path))
            arrays = {name: np.array(bundle[name], copy=True) for name in
                      ("probabilities", "logits", "labels", "lengths", "prefix_lengths", "indices")}
        _validate_predictions(arrays, expected_metadata)
    except (OSError, KeyError, json.JSONDecodeError, EOFError) as exc:
        raise ValueError(f"Unreadable/corrupt prediction cache {path}: {exc}") from exc
    arrays["metadata"] = actual_metadata
    return arrays


def _save_prediction_cache(path, arrays, metadata) -> None:
    path = Path(path).expanduser()
    _validate_predictions(arrays, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream,
                                **{name: arrays[name] for name in
                                   ("probabilities", "logits", "labels", "lengths", "prefix_lengths", "indices")},
                                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint_model(checkpoint_path, cfg: dict, device="cuda", allow_smoke=False):
    """Load a local project checkpoint and its unchanged official data contract.

    ``allow_smoke=True`` is reserved for an explicitly labelled diagnostic. It
    does not turn a partial smoke checkpoint into a trained baseline.
    """
    import torch
    from qd_gru.data import build_cache, load_meta
    from qd_gru.model import GRUClassifier

    checkpoint_path = Path(checkpoint_path).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not all(key in checkpoint for key in
            ("model", "config", "classes", "scale", "epoch")):
        raise ValueError("This is not a GRU baseline/ranking checkpoint")
    smoke = bool(checkpoint.get("smoke_only", False))
    if not allow_smoke and (smoke or checkpoint.get("completed_epoch") is not True):
        raise ValueError("A complete-epoch trained checkpoint is required; smoke weights are diagnostic only")
    trained = checkpoint["config"]
    if list(checkpoint["classes"]) != list(cfg["data"]["classes"]):
        raise ValueError("Checkpoint class/label order differs from the requested data")
    if list(trained["data"]["classes"]) != list(checkpoint["classes"]):
        raise ValueError("Checkpoint class metadata is internally inconsistent")
    if int(trained["data"]["max_len"]) != int(cfg["data"]["max_len"]):
        raise ValueError("Checkpoint max_len differs from the requested data")
    if trained["model"] != cfg["model"]:
        raise ValueError("Checkpoint architecture differs from the requested GRU model")
    cache = build_cache(cfg["data"])
    meta = load_meta(cache)
    if list(meta["classes"]) != list(checkpoint["classes"]):
        raise ValueError("Official data cache and checkpoint class orders disagree")
    if not math.isclose(float(checkpoint["scale"]), float(meta["scale"]), rel_tol=1e-12, abs_tol=0):
        raise ValueError("Data cache normalization differs from the checkpoint train normalization")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this package in the GPU VM SSH terminal.")
    torch.set_num_threads(int(cfg.get("eval", {}).get("cpu_threads", 2)))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GRUClassifier(trained["model"], num_classes=len(meta["classes"]))
    model.load_state_dict(checkpoint["model"])
    model = model.to(device=target, dtype=torch.float32).eval()
    return model, checkpoint, cache, meta


def prepare_predictions(model, split, fractions, checkpoint_path, cache_file, classes,
                        batch_size=512, device="cuda", limit=None, seed=0,
                        smoke=False, data_id=None) -> dict:
    """Compute or validate a cache of all scheduled prefixes, without stopping.

    ``split`` is a SketchSplit on CPU or GPU; selected inputs are moved to device
    internally. ``indices`` always identify rows of the *passed* split. Optional
    limit selects a seeded, sorted subset used consistently for every returned
    array. A workflow that already selected rows should leave limit=None and
    retain its external original-row mapping. Use batch_size=1 for final test.
    """
    import torch
    from qd_gru.data import SketchSplit, prefix_lengths

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable for prefix prediction extraction")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version(),
               "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else "CPU"}
    fractions = _fractions(fractions)
    n = len(split)
    if n < 1:
        raise ValueError("Cannot cache an empty prediction split")
    if limit is not None and (int(limit) != limit or int(limit) < 1):
        raise ValueError("limit must be a positive integer")
    if limit is not None and int(limit) < n:
        indices = np.sort(np.random.default_rng(int(seed)).choice(n, int(limit), replace=False)).astype(np.int64)
    else:
        indices = np.arange(n, dtype=np.int64)
    metadata = _metadata(split, fractions, checkpoint_path, classes, int(batch_size),
                         device, indices, seed, smoke, data_id, runtime)
    cache_file = Path(cache_file).expanduser()
    if cache_file.exists():
        cached = _load_prediction_cache(cache_file, metadata)
        source_labels = _numpy(split.labels)[indices]
        source_lengths = _numpy(split.lengths)[indices]
        if not np.array_equal(cached["labels"], source_labels) or not np.array_equal(cached["lengths"], source_lengths):
            raise ValueError("Cached labels/lengths disagree with the source data")
        print(f"reusing prediction cache: {cache_file}", flush=True)
        return cached

    if len(indices) != n:
        rows = torch.as_tensor(indices, dtype=torch.long, device=split.points.device)
        selected = SketchSplit(split.points[rows], split.lengths[rows], split.labels[rows], split.scale)
    else:
        selected = split
    selected = selected.to(target)
    model = model.to(device=target, dtype=torch.float32).eval()
    probabilities = np.empty((len(indices), len(fractions), len(classes)), dtype=np.float32)
    logits_array = np.empty_like(probabilities)
    at = 0
    with torch.inference_mode(), torch.autocast(device_type=target.type, enabled=False):
        for x, lengths, labels in selected.batches(int(batch_size), shuffle=False):
            logits = model(x.float())
            rows = torch.arange(len(labels), device=target)[:, None]
            positions = prefix_lengths(lengths, fractions) - 1
            observed = logits[rows, positions].float()
            count = len(labels)
            logits_array[at:at + count] = observed.cpu().numpy()
            probabilities[at:at + count] = observed.softmax(-1).cpu().numpy()
            at += count
            if at == len(indices) or (at // int(batch_size)) % 100 == 0:
                print(f"prefix predictions: {at:,}/{len(indices):,}; batch={batch_size}", flush=True)
    if at != len(indices):
        raise RuntimeError("Prediction extraction did not visit the complete selected split")
    lengths = _numpy(selected.lengths).astype(np.int64, copy=False)
    arrays = {"probabilities": probabilities, "logits": logits_array,
              "labels": _numpy(selected.labels).astype(np.int64, copy=False),
              "lengths": lengths, "prefix_lengths": _prefix_lengths_numpy(lengths, fractions),
              "indices": indices}
    _save_prediction_cache(cache_file, arrays, metadata)
    arrays["metadata"] = metadata
    print(f"saved prediction cache: {cache_file}", flush=True)
    return arrays
