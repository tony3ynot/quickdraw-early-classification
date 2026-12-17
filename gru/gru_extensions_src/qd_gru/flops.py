"""Matrix MAC estimates; one multiply-accumulate is reported as one FLOP.

Counts input embedding, GRU input/recurrent matrix products (all three gates),
and one classifier head per distinct observation. Excludes bias, nonlinearities,
LayerNorm, gate elementwise products, additions and softmax. These are analytical
matrix-operation estimates, not GPU hardware instruction counts.
"""
from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral


def _dimensions(config: dict) -> tuple[int, int, int, int]:
    if "n_layers" in config and "num_layers" in config:
        if int(config["n_layers"]) != int(config["num_layers"]):
            raise ValueError("n_layers and num_layers disagree")
    d_in = int(config.get("d_in", 3))
    embed = int(config.get("d_model", 256))
    hidden = int(config.get("hidden_size", embed))
    layers = int(config.get("n_layers", config.get("num_layers", 2)))
    if min(d_in, embed, hidden, layers) <= 0:
        raise ValueError("Model dimensions must be positive")
    if config.get("bidirectional", False):
        raise ValueError("Only unidirectional GRU FLOPs are defined")
    return d_in, embed, hidden, layers


def flops_per_point(model_config: dict) -> int:
    d_in, embed, hidden, layers = _dimensions(model_config)
    total = d_in * embed
    for layer in range(layers):
        layer_input = embed if layer == 0 else hidden
        total += 3 * hidden * layer_input + 3 * hidden * hidden
    return total


def head_flops(model_config: dict, num_classes: int) -> int:
    if num_classes < 2:
        raise ValueError("num_classes must be at least two")
    return _dimensions(model_config)[2] * int(num_classes)


def prefix_flops(length: int, model_config: dict, num_classes: int) -> int:
    if not isinstance(length, Integral) or length < 1:
        raise ValueError("Prefix length must be a positive integer")
    return int(length) * flops_per_point(model_config) + head_flops(model_config, num_classes)


def cumulative_flops(prefix_lengths: Iterable[int], mode: str,
                     model_config: dict, num_classes: int) -> int:
    """Cost of observations actually executed up to and including stopping.

    Nondecreasing repeated prefix lengths reuse their prediction and add no cost.
    For streaming, each distinct new point is encoded exactly once; both modes
    classify once per distinct readout. Passing an empty schedule yields zero.
    """
    if mode not in {"recompute", "stream_chunk", "stream_token"}:
        raise ValueError(f"Unknown inference mode: {mode}")
    distinct: list[int] = []
    previous = 0
    for length in prefix_lengths:
        if not isinstance(length, Integral) or length < 1:
            raise ValueError("Prefix lengths must be positive integers")
        length = int(length)
        if length < previous:
            raise ValueError("Prefix lengths must be nondecreasing")
        if length != previous:
            distinct.append(length)
        previous = length
    if not distinct:
        return 0
    points = sum(distinct) if mode == "recompute" else distinct[-1]
    return points * flops_per_point(model_config) + len(distinct) * head_flops(model_config, num_classes)
