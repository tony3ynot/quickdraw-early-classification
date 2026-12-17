"""Check that the model uses no information from future points (causality) and that streaming inference is exact.

Run (from the repo root on the VM):  python -m tests.test_causality

Three checks:
  1. Changing later points does not change the outputs at earlier positions.
  2. Inference on a prefix alone gives the same result as feeding the whole sequence and reading the same position.
     (Validation during training relies on this property to run inference on the full sequence only once.)
  3. Feeding points one at a time while keeping the state (step) gives the same result as feeding everything at once (forward).
     (This is what justifies reporting the compute of the streaming mode.)
"""
import torch

from qd.model import MambaClassifier


@torch.no_grad()
def test_causality() -> None:
    torch.manual_seed(0)
    model = MambaClassifier(n_classes=20).cuda().eval()
    x = torch.randn(2, 60, 3, device="cuda")
    full = model(x)

    cut = 25
    changed = x.clone()
    changed[:, cut:] = torch.randn_like(changed[:, cut:])  # replace every point from the 25th on with different values
    diff_future = (model(changed)[:, :cut] - full[:, :cut]).abs().max().item()
    assert diff_future < 1e-4, f"future points change past outputs: {diff_future}"

    diff_prefix = (model(x[:, :cut], last_only=True) - full[:, cut - 1]).abs().max().item()
    assert diff_prefix < 1e-4, f"prefix inference differs from full inference: {diff_prefix}"

    print(f"causality OK (change when future points vary {diff_future:.2e}, prefix vs. full {diff_prefix:.2e})")


@torch.no_grad()
def test_streaming_matches_forward() -> None:
    torch.manual_seed(0)
    model = MambaClassifier(n_classes=20).cuda().eval()
    x = torch.randn(2, 60, 3, device="cuda")
    full = model(x)  # [2, 60, 20]

    state = model.init_stream_state(batch_size=2)
    stepped = torch.stack(
        [model.classify(model.step(x[:, t], state)) for t in range(x.shape[1])], dim=1)
    diff = (stepped - full).abs().max().item()
    assert diff < 1e-3, f"streaming inference differs from full inference: {diff}"

    print(f"streaming OK (max logit difference between step and forward {diff:.2e})")


if __name__ == "__main__":
    test_causality()
    test_streaming_matches_forward()
