"""Batch-1, FP32 online measurements for fixed and GRU-ECEC stopping.

ECEC follows Lv et al., IEEE Access 2019, Eq. (3) and (7): the table is
``R[observation, predicted_class, true_class]``. All previous predictions,
including predictions of different classes, contribute to the current class's
fused confidence. This confidence is not a calibrated posterior probability.

The model's matrix MACs are accounted for by the caller. ECEC's additional
arithmetic is returned separately: C subtractions, C multiplications and one
subtraction at every distinct readout. Table fitting is offline and excluded.

Torch is optional at import time so the NumPy fusion tests can run anywhere.
Actual model measurements require PyTorch in the existing VM environment.
"""
from __future__ import annotations

import math
import time
from numbers import Integral

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


MODES = ("recompute", "stream_chunk", "stream_token")


def _validated_table(table, n_observations=None):
    table = np.asarray(table, dtype=np.float64)
    if (table.ndim != 3 or table.shape[0] < 1 or table.shape[1] < 2
            or table.shape[1] != table.shape[2]):
        raise ValueError("ECEC table must have shape [K, C_pred, C_true], C >= 2")
    if n_observations is not None and table.shape[0] != n_observations:
        raise ValueError("ECEC table and observation schedule have different lengths")
    if not np.isfinite(table).all() or np.any(table < 0) or np.any(table > 1):
        raise ValueError("ECEC table entries must be finite probabilities")
    if not np.allclose(table.sum(axis=-1), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("Each ECEC predicted-class row must sum to one")
    return table


class FusionState:
    """A fresh survival vector for ONE sketch; call update at NEW points only.

    Duplicate-prefix handling belongs to run_policy, which reuses both the old
    class prediction and the old score. No class-change reset is performed.
    """

    def __init__(self, table):
        self.table = _validated_table(table)
        self.n_classes = self.table.shape[1]
        self.survival = np.ones(self.n_classes, dtype=np.float64)
        self.last_observation = -1

    def update(self, observation: int, prediction: int) -> float:
        if not isinstance(observation, Integral) or not 0 <= observation < len(self.table):
            raise ValueError("Observation index is outside the ECEC table")
        if observation <= self.last_observation:
            raise ValueError("Fusion observations must be strictly increasing")
        if not isinstance(prediction, Integral) or not 0 <= prediction < self.n_classes:
            raise ValueError("Prediction is outside the ECEC class vocabulary")
        self.survival *= 1.0 - self.table[observation, prediction, :]
        self.last_observation = int(observation)
        return float(1.0 - self.survival[prediction])


def _observation_lengths(n_obs, n_points):
    observations = list(n_obs)
    if not observations or any(not isinstance(m, Integral) for m in observations):
        raise ValueError("Observation lengths must be a nonempty integer sequence")
    observations = [int(m) for m in observations]
    if any(m < 1 or m > n_points for m in observations):
        raise ValueError("Observation lengths must be in [1, N]")
    if any(b < a for a, b in zip(observations, observations[1:])):
        raise ValueError("Observation lengths must be nondecreasing")
    return observations


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_policy(model, x, n_obs, spec, mode="recompute"):
    """Run one prepared [1,N,3] FP32 sketch, never looking at its label.

    ``spec`` is {type: 'fixed'|'ecec', threshold: number, table: optional R}.
    A finite threshold above one is allowed to request final-observation-only
    classification. The final scheduled observation always stops, even if the
    same prefix was already seen at the previous nominal fraction.

    Latency includes each distinct forward call, head, softmax/max, CPU reads,
    ECEC fusion and its threshold decision. Input views, initial hidden/fusion
    state allocation, data preparation, warmup and cost accounting are outside
    the timed intervals. An identical prefix adds no model call or cost.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for online inference; activate ~/venvs/qd")
    if mode not in MODES:
        raise ValueError(f"Unsupported inference mode: {mode}")
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] < 1 or x.shape[2] != 3:
        raise ValueError("Evaluation requires a nonempty [1,N,3] sketch")
    if x.dtype != torch.float32:
        raise ValueError("Online evaluation requires an FP32 input tensor")
    observations = _observation_lengths(n_obs, x.shape[1])
    kind = spec.get("type")
    if kind not in ("fixed", "ecec"):
        raise ValueError("Policy type must be 'fixed' or 'ecec'")
    threshold = float(spec["threshold"])
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Policy threshold must be finite and nonnegative")
    fusion = None
    if kind == "ecec":
        table = _validated_table(spec["table"], len(observations))
        fusion = FusionState(table)
    model.eval()
    hidden_zero = x.new_zeros((model.gru.num_layers, 1, model.gru.hidden_size))
    hidden = hidden_zero
    seen, prediction = 0, -1
    confidence, score = 0.0, 0.0
    latency = 0.0
    processed, readouts, policy_arithmetic_ops = 0, 0, 0
    with torch.inference_mode(), torch.autocast(device_type=x.device.type, enabled=False):
        for k, m in enumerate(observations):
            if m != seen:
                new_x = x[:, :m] if mode == "recompute" else x[:, seen:m]
                token_views = list(new_x.split(1, dim=1)) if mode == "stream_token" else None
                _sync(x.device)
                started = time.perf_counter()
                if mode == "recompute":
                    logits = model(new_x, last_only=True, hidden=hidden_zero)
                elif mode == "stream_chunk":
                    logits, hidden = model(new_x, last_only=True, hidden=hidden, return_hidden=True)
                else:
                    for token in token_views:
                        feature, hidden = model.encode(token, hidden=hidden)
                    logits = model.classify(feature[:, -1])
                top = logits.float().softmax(-1).max(-1)
                confidence, prediction = top.values.item(), top.indices.item()
                score = fusion.update(k, prediction) if fusion is not None else confidence
                should_stop = score >= threshold or k == len(observations) - 1
                latency += time.perf_counter() - started
                # Bookkeeping deliberately happens after the timed computation.
                processed += m if mode == "recompute" else m - seen
                readouts += 1
                if fusion is not None:
                    policy_arithmetic_ops += 2 * fusion.n_classes + 1
                seen = m
            else:
                should_stop = score >= threshold or k == len(observations) - 1
            if should_stop:
                return {
                    "stop_index": k, "pred": prediction, "confidence": confidence,
                    "policy_score": score, "latency": latency,
                    "points_processed": processed, "n_readouts": readouts,
                    "observed_points": m, "policy_arithmetic_ops": policy_arithmetic_ops,
                }
    raise AssertionError("Unreachable stop policy state")


def evaluate_online(model, split, fractions, spec, mode,
                    warmup_iters=100, progress_every=1000):
    """Measure an entire selected split, sequentially at batch size ONE.

    Sampling/subsetting, when requested, must already have happened before this
    function. Initial state is reset for every sketch and every warmup sketch.
    No label is provided to run_policy. Returned latencies are seconds.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for online evaluation")
    from qd_gru.data import prefix_lengths

    if len(split) < 1:
        raise ValueError("Cannot evaluate an empty split")
    if not isinstance(warmup_iters, Integral) or warmup_iters < 0:
        raise ValueError("warmup_iters must be a nonnegative integer")
    if not isinstance(progress_every, Integral) or progress_every < 0:
        raise ValueError("progress_every must be a nonnegative integer")
    observations = prefix_lengths(split.lengths, fractions).cpu().numpy()
    device = split.points.device

    def sketch(index):
        return split.batch(torch.tensor([index], device=device))[0]

    for i in range(min(int(warmup_iters), len(split))):
        run_policy(model, sketch(i), observations[i], spec, mode)
    dtypes = {
        "stop_index": np.int64, "pred": np.int64, "confidence": np.float64,
        "policy_score": np.float64, "latency": np.float64,
        "points_processed": np.int64, "n_readouts": np.int64,
        "observed_points": np.int64, "policy_arithmetic_ops": np.int64,
    }
    records = {key: np.empty(len(split), dtype=dtype) for key, dtype in dtypes.items()}
    for i in range(len(split)):
        item = run_policy(model, sketch(i), observations[i], spec, mode)
        for key in records:
            records[key][i] = item[key]
        if progress_every and ((i + 1) % progress_every == 0 or i + 1 == len(split)):
            label = spec.get("name", spec["type"])
            print(f"[{label}/{mode}] {i + 1:,}/{len(split):,} sketches", flush=True)
    return records
