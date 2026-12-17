from pathlib import Path
import unittest

import numpy as np

from qd import agc
from gru_stop.contracts import (ROOT, COUNTS, FRACTIONS, load_config, partitions, selected_indices,
                                prediction_costs, smoke_config, verify_upstream)
from gru_stop.export import plan


class SharedProtocolTests(unittest.TestCase):
    def test_original_source_files_and_partition_unchanged(self):
        self.assertGreaterEqual(len(verify_upstream()["upstream_files_unchanged"]),4)
        p=partitions(ROOT/"data_splits/validation_partitions.npz")
        self.assertEqual([len(v) for v in p.values()],[10000,20000,20000])

    def test_same_official_plan_for_two_frozen_backbones(self):
        for model in ("baseline","ranking"):
            p=plan(load_config(ROOT/f"configs/stop_score_gru_{model}.yaml"))
            self.assertFalse(p["backbone_retraining"])
            self.assertEqual([x["count"] for x in p["extraction"].values()],[1400000,50000,50000])
            self.assertEqual(p["head_seeds"],[0,1,2])
            self.assertEqual(p["features"],{"current":52,"history":63})

    def test_smoke_preserves_three_original_validation_roles(self):
        cfg=smoke_config(load_config(ROOT/"configs/stop_score_gru_baseline.yaml"))
        p=partitions(cfg["partitions"])
        ids=selected_indices("valid",True,p)
        self.assertEqual(len(ids),600)
        self.assertEqual([len(np.intersect1d(ids,v)) for v in p.values()],[200,200,200])
        self.assertEqual(len(np.unique(ids//2500)),20)
        self.assertIn("smoke",cfg["traces"]["train"]["path"])

    def test_nominal_head_calls_include_duplicate_prefixes(self):
        # A 2-point sketch: the same prefix repeats at several nominal times.
        obs=np.array([[1,1,1,1,1,2,2,2,2,2]])
        c=prediction_costs(np.array([3]),obs,n_features=52,hidden=128)
        self.assertEqual(c["classifier_readouts"][0],1)
        self.assertEqual(c["score_calls"][0],4)
        self.assertEqual(c["score_head_macs"][0],23168*4)
        self.assertEqual(c["stream_model_macs"][0],787200+5120)


class AgcRegressionTests(unittest.TestCase):
    def test_boundary_infinity_and_final_fallback(self):
        x=np.array([[.3,.8,.2],[.2,.8,.9]])
        np.testing.assert_array_equal(agc.stop_indices(x,[.3,np.inf,np.inf]),[0,2])
        np.testing.assert_array_equal(agc.deserialize_thresholds([.3,None,None]),[.3,np.inf,np.inf])
        self.assertEqual(agc.serialize_thresholds([.3,np.inf,np.inf]),[.3,None,None])

    def test_harmful_loss_excludes_always_wrong(self):
        pred=np.array([[1,0],[1,1],[0,1],[0,0]])
        np.testing.assert_array_equal(agc.gap_losses(pred,np.zeros(4,dtype=int),np.zeros(4,dtype=int)),[True,False,False,False])

    def test_fixed_sequence_keeps_certified_later_times(self):
        n=1000
        confidence=np.full((n,3),.5)
        # Early observations are wrong; final predictions are correct.
        pred=np.zeros((n,3),dtype=int);pred[:,0]=1
        chosen,audit=agc.fixed_sequence_test(confidence,pred,np.zeros(n,dtype=int),np.zeros(3),.03,.01)
        self.assertEqual([a["accepted"] for a in audit],[True,True,False])
        self.assertTrue(np.isinf(chosen[0]));self.assertEqual(chosen[1],0.)

    def test_small_diagnostic_can_have_no_retained_time(self):
        # Even zero observed losses need enough holdout examples for delta=.01.
        x=np.ones((64,3));pred=np.zeros((64,3),dtype=int)
        threshold,audit=agc.fixed_sequence_test(x,pred,np.zeros(64,dtype=int),np.zeros(3),.03,.01)
        self.assertTrue(np.all(np.isinf(threshold)))
        self.assertFalse(audit[0]["accepted"])


if __name__ == "__main__":
    unittest.main()
