"""Check that the inputs to the stop-score head use no predictions from future steps.

Run (from the repo root):  python -m tests.test_stop_features

Changing all logits after step t must leave the inputs up to step t unchanged.
Both the current-step input and the past-history input are checked.
"""
import torch

from qd.stop_scores import build_features


def test_features_are_causal() -> None:
    torch.manual_seed(0)
    logits = torch.randn(64, 10, 20)
    for history in (False, True):
        base = build_features(logits, history)
        for cut in range(1, 10):
            changed = logits.clone()
            changed[:, cut:] = torch.randn_like(changed[:, cut:])
            diff = (build_features(changed, history)[:, :cut] - base[:, :cut]).abs().max().item()
            assert diff == 0.0, f"history={history}, cut={cut}: future predictions leaked into the input ({diff})"
        print(f"features OK (history={history}, input size {base.shape[-1]})")


if __name__ == "__main__":
    test_features_are_causal()
