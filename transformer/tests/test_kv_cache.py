"""Cached chunk equivalence, reset isolation, and independent FLOPs checks."""
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from qd.flops import cached_forward_flops, forward_flops
from qd.models.transformer import TransformerClassifier
from qd.evaluate_cache import run_one
from qd.data import prefix_lengths


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunks", [[1] * 13, [3, 1, 5, 4], [13]])
@torch.inference_mode()
def test_chunk_outputs_match_recompute(device, chunks):
    torch.manual_seed(37)
    model = TransformerClassifier(20).to(device).eval()
    points = torch.randn(2, sum(chunks), 3, device=device)
    expected = model(points)
    state = model.init_kv_cache(batch_size=2)
    start = 0
    for count in chunks:
        output = model.forward_cached(points[:, start:start + count], state, last_only=False)
        torch.testing.assert_close(output, expected[:, start:start + count], atol=3e-5, rtol=3e-5)
        start += count
        assert state.length == start


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_reused_cache_has_no_previous_sketch_information(device):
    model = TransformerClassifier(20).to(device).eval()
    state = model.init_kv_cache()
    old = torch.randn(1, 150, 3, device=device)
    model.forward_cached(old, state)
    state.reset()
    new = torch.randn(1, 11, 3, device=device)
    model.forward_cached(new[:, :4], state)
    actual = model.forward_cached(new[:, 4:], state)
    torch.testing.assert_close(actual, model(new, last_only=True), atol=3e-5, rtol=3e-5)
    assert state.allocated_bytes == 819200


def test_cache_is_inference_only_and_range_is_checked():
    model = TransformerClassifier(20)
    state = model.init_kv_cache()
    with pytest.raises(RuntimeError, match="eval-mode"):
        model.forward_cached(torch.zeros(1, 1, 3), state)
    model.eval()
    with pytest.raises(ValueError, match="positional"):
        model.forward_cached(torch.zeros(1, 201, 3), state)


@pytest.mark.parametrize("past,new", [(0, 1), (0, 17), (7, 1), (7, 11), (90, 10)])
@torch.inference_mode()
def test_cached_flops_match_pytorch_profiler(past, new):
    model = TransformerClassifier(20).eval()
    cache = model.init_kv_cache()
    if past:
        model.forward_cached(torch.randn(1, past, 3), cache)
    with sdpa_kernel(SDPBackend.MATH):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    with_flops=True) as profile:
            model.forward_cached(torch.randn(1, new, 3), cache)
    counted = sum(event.flops for event in profile.key_averages()
                  if event.key in {"aten::mm", "aten::addmm", "aten::bmm"}) // 2
    assert counted == cached_forward_flops(model, new, past)
    if past == 0:
        assert counted == forward_flops(model, new)


@pytest.mark.parametrize("threshold,stop,points,calls", [(1.0, 9, 3, 3), (.05, 0, 1, 1)])
@torch.inference_mode()
def test_paired_stopping_counts_duplicate_prefixes_once(monkeypatch, threshold, stop, points, calls):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    torch.manual_seed(91)
    model = TransformerClassifier(20).eval()
    sketch = torch.randn(1, 3, 3)
    observations = prefix_lengths(torch.tensor([3]), [i / 10 for i in range(1, 11)])[0].numpy()
    state = model.init_kv_cache()
    recompute = run_one(model, sketch, observations, threshold, "recompute", state)
    cached = run_one(model, sketch, observations, threshold, "cache", state)
    assert recompute[0] == cached[0] == stop
    assert recompute[1] == cached[1]
    assert cached[4] == points and cached[5] == calls
    assert recompute[5] == calls
    assert cached[6] <= recompute[6]
