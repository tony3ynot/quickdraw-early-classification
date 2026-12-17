"""Shared feature causality and online-prefix parity; requires PyTorch."""
import importlib.util
import unittest

HAS_TORCH=importlib.util.find_spec("torch") is not None

@unittest.skipUnless(HAS_TORCH,"PyTorch unavailable; run feature checks in the GRU VM environment")
class StopFeatureTests(unittest.TestCase):
    def test_features_are_causal_and_keep_reference_dimensions(self):
        import torch
        from qd.stop_scores import build_features
        torch.manual_seed(0)
        logits=torch.randn(64,10,20)
        for history in (False,True):
            base=build_features(logits,history)
            self.assertEqual(base.shape[-1],63 if history else 52)
            for cut in range(1,10):
                changed=logits.clone();changed[:,cut:]=torch.randn_like(changed[:,cut:])
                self.assertTrue(torch.equal(build_features(changed,history)[:,:cut],base[:,:cut]))

    def test_online_zero_future_buffer_matches_full_trace_current_feature(self):
        import torch
        from qd.stop_scores import build_features
        torch.manual_seed(7)
        logits=torch.randn(3,10,20)
        for history in (False,True):
            full=build_features(logits,history)
            for t in range(10):
                buffer=torch.zeros_like(logits);buffer[:,:t+1]=logits[:,:t+1]
                self.assertTrue(torch.equal(build_features(buffer,history)[:,t],full[:,t]))

if __name__ == "__main__":
    if not HAS_TORCH:raise SystemExit("PyTorch is required. Use ~/venvs/qd/bin/python in the GPU VM.")
    unittest.main()
