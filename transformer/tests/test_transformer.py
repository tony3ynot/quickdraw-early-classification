"""Causality, padding, stopping-policy, and independent compute checks."""
import io

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from qd.common import count_parameters
from qd.data import SketchSplit, prefix_lengths
from qd.evaluate import _run_recompute, early_stopping_eval, summarize
from qd.flops import forward_flops
from qd.model import build_model
from qd.models.transformer import TransformerClassifier
from qd.train import dense_cross_entropy, validate, validate_one_at_a_time


FRACTIONS = [i / 10 for i in range(1, 11)]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_future_changes_and_prefixes(device):
    torch.manual_seed(42)
    model = TransformerClassifier(20).to(device).eval()
    x = torch.randn(2, 60, 3, device=device)
    full = model(x)
    changed = x.clone()
    changed[:, 25:] = torch.randn_like(changed[:, 25:]) * 100
    torch.testing.assert_close(model(changed)[:, :25], full[:, :25], atol=2e-5, rtol=2e-5)
    for length in (1, 6, 25, 59, 60):
        torch.testing.assert_close(model(x[:, :length], last_only=True), full[:, length - 1],
                                   atol=2e-5, rtol=2e-5)


def test_parameter_budget_and_independent_initialization():
    model = build_model({"type": "transformer"}, n_classes=20)
    assert len(model.blocks) == 4
    assert count_parameters(model) == 796436
    assert not torch.equal(model.blocks[0].self_attn.in_proj_weight,
                           model.blocks[1].self_attn.in_proj_weight)


def test_padding_does_not_change_loss_or_valid_outputs():
    torch.manual_seed(7)
    model = TransformerClassifier(20, dropout=0).eval()
    x = torch.randn(2, 10, 3)
    lengths, labels = torch.tensor([4, 10]), torch.tensor([2, 5])
    original = model(x)
    changed = x.clone()
    changed[0, 4:] = 123
    output = model(changed)
    torch.testing.assert_close(output[0, :4], original[0, :4])
    torch.testing.assert_close(dense_cross_entropy(output, lengths, labels),
                               dense_cross_entropy(original, lengths, labels))


def test_gradient_cannot_flow_from_future_points():
    model = TransformerClassifier(20, dropout=0)
    x = torch.randn(1, 12, 3, requires_grad=True)
    model(x)[0, 4].sum().backward()
    assert x.grad[:, :5].abs().sum() > 0
    assert torch.count_nonzero(x.grad[:, 5:]) == 0


def test_checkpoint_round_trip():
    model = TransformerClassifier(20).eval()
    blob = io.BytesIO()
    torch.save(model.state_dict(), blob)
    blob.seek(0)
    restored = TransformerClassifier(20).eval()
    restored.load_state_dict(torch.load(blob, weights_only=True))
    x = torch.randn(1, 10, 3)
    torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 3, 40, 184])
def test_prefix_rounding(length):
    actual = prefix_lengths(torch.tensor([length]), FRACTIONS)[0]
    expected = torch.tensor([max(1, (length * k + 9) // 10) for k in range(1, 11)])
    torch.testing.assert_close(actual, expected)


class LengthPredictor(torch.nn.Module):
    def __init__(self, confident_at):
        super().__init__()
        self.confident_at = confident_at
        self.called_lengths = []

    def forward(self, x, last_only=False):
        self.called_lengths.append(x.shape[1])
        output = torch.zeros(1, 20)
        output[0, x.shape[1] % 20] = 10 if x.shape[1] >= self.confident_at else 1
        return output


def test_stopping_and_duplicate_prefixes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model = LengthPredictor(confident_at=2)
    obs = prefix_lengths(torch.tensor([3]), FRACTIONS)[0].numpy()
    stop, pred, conf, _, points, calls = _run_recompute(model, torch.zeros(1, 3, 3), obs, .9)
    assert stop == 3 and pred == 2 and conf >= .9
    assert model.called_lengths == [1, 2]
    assert points == 3 and calls == 2


def test_fallback_at_final_observation(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model = LengthPredictor(confident_at=999)
    obs = prefix_lengths(torch.tensor([3]), FRACTIONS)[0].numpy()
    stop, pred, conf, _, _, calls = _run_recompute(model, torch.zeros(1, 3, 3), obs, .9)
    assert stop == 9 and pred == 3 and conf < .9
    assert calls == 3


def test_threshold_is_inclusive(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr("qd.evaluate._read_top", lambda logits: (.9, 4))
    result = _run_recompute(LengthPredictor(999), torch.zeros(1, 10, 3), range(1, 11), .9)
    assert result[0] == 0 and result[1] == 4


@pytest.mark.parametrize("length", [1, 17, 100])
@torch.no_grad()
def test_flops_against_pytorch_matmul_profiler(length):
    model = TransformerClassifier(20).eval()
    x = torch.randn(1, length, 3)
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with sdpa_kernel(SDPBackend.MATH):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        with_flops=True) as prof:
                model(x, last_only=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    measured = sum(event.flops for event in prof.key_averages()
                   if event.key in {"aten::addmm", "aten::mm", "aten::bmm"}) // 2
    assert measured == forward_flops(model, length)


@torch.no_grad()
def test_cumulative_cost_counts_each_executed_prefix(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model = TransformerClassifier(20).eval()
    split = SketchSplit(torch.zeros(1, 3, 3, dtype=torch.int16),
                        torch.tensor([3]), torch.tensor([0]), 1.)
    rec = early_stopping_eval(model, split, torch.tensor([0]), FRACTIONS,
                             threshold=1.0, warmup_iters=0, mode="recompute")
    assert rec["cumulative_flops"][0] == sum(forward_flops(model, n) for n in (1, 2, 3))
    assert rec["points_processed"][0] == 6 and rec["n_readouts"][0] == 3
    summary = summarize(rec, np.array([rec["pred"][0]]), FRACTIONS, 1., ["class"], None, 0)
    assert summary["mean_earliness"] == 1.0
    assert summary["stopping_accuracy"] == 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_precomputed_validation_matches_original_batched_calculation(device):
    torch.manual_seed(17)
    model = TransformerClassifier(20).to(device).eval()
    lengths = torch.tensor([3, 17, 9, 20, 11], device=device)
    split = SketchSplit(torch.randint(-20, 20, (5, 20, 3), dtype=torch.int16, device=device),
                        lengths, torch.tensor([0, 2, 5, 8, 19], device=device), 50.8418)
    original = validate(model, split, FRACTIONS, batch_size=5, amp=False)
    optimized = validate_one_at_a_time(model, split, FRACTIONS, amp=False)
    assert optimized["acc_by_fraction"] == original["acc_by_fraction"]
    assert optimized["loss"] == pytest.approx(original["loss"], abs=1e-6)
