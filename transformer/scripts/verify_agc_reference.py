"""Optional reproducible primary-source comparison, never part of training."""
import argparse
import contextlib
import hashlib
import io
import json
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom

# Allow both python scripts/... and module invocation.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qd.agc import candidate_screening, fixed_sequence_test

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
reference = json.loads((Path(__file__).resolve().parent.parent/"AGC_REFERENCE.json").read_text())
revision = reference["revision"]
source = urllib.request.urlopen(
    f"https://raw.githubusercontent.com/liranringel/etc/{revision}/conditional_calibration.py", timeout=30).read()
if hashlib.sha256(source).hexdigest() != reference["conditional_calibration_py_sha256"]:
    raise RuntimeError("Pinned primary-source checksum mismatch")
namespace = {"bin_p_value": lambda k,n,a: binom.cdf(k,n,a)}
exec(compile(source.decode().replace("from ltt import bin_p_value", ""), "pinned_agc_reference", "exec"), namespace)

class Model:
    def __init__(self, confidence, predictions):
        self.confidence = torch.tensor(confidence, dtype=torch.float64)
        self.scores = torch.nn.functional.one_hot(torch.tensor(predictions), 4).float()

    def forward(self, unused):
        return {"all_is_correct_estimation": self.confidence, "all_scores": self.scores}

rng = np.random.default_rng(26)
for trial in range(60):
    n,k = 300,7
    labels = rng.integers(4, size=n)
    good = rng.random((n,k)) < np.linspace(.3,.95,k)
    predictions = np.where(good, labels[:,None], (labels[:,None]+rng.integers(1,4,size=(n,k)))%4)
    confidence = np.clip(rng.uniform(.2,1,(n,k))+.15*good,.01,.999)
    settings = types.SimpleNamespace(n_timesteps=k, lambdas_step=.02,
                                    accuracy_gap=[.03,.1,.2][trial%3], ltt_delta=.025)
    candidate = namespace["candidate_screening"](settings,Model(confidence,predictions),np.zeros(n),torch.tensor(labels))
    actual = candidate_screening(confidence,predictions,labels,settings.accuracy_gap,settings.lambdas_step)
    np.testing.assert_allclose(actual,candidate.numpy(),atol=1e-7,rtol=0)
    good = rng.random((n,k)) < np.linspace(.3,.95,k)
    predictions = np.where(good,labels[:,None],(labels[:,None]+rng.integers(1,4,size=(n,k)))%4)
    confidence = np.clip(rng.uniform(.2,1,(n,k))+.15*good,.01,.999)
    with contextlib.redirect_stdout(io.StringIO()):
        expected = namespace["testing"](settings,Model(confidence,predictions),np.zeros(n),torch.tensor(labels),candidate)
    chosen, _ = fixed_sequence_test(confidence,predictions,labels,actual,settings.accuracy_gap,settings.ltt_delta)
    np.testing.assert_allclose(chosen,expected.numpy(),atol=1e-7,rtol=0)
result={"status":"PASS","trials":60,"stage_comparisons":120,"threshold_tolerance":1e-7,"reference":reference}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
print("PASS: 60 random trials / 120 stage comparisons against pinned official AGC")
