"""Research invariants: loss semantics, calibration order, leakage, exact resume."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from qd.agc import (candidate_screening, deserialize_thresholds, fixed_sequence_test,
                    gap_losses, serialize_thresholds, stop_indices)
from qd.data import SketchSplit, prefix_lengths
from qd.flops import cached_forward_flops, forward_flops
from qd.models.transformer import TransformerClassifier
from qd.study_common import validation_partitions
from qd.study_evaluate import run_policy
from qd.study_report import classification_metrics
from qd.study_train import dense_kd_loss, train_arm


def test_harmful_gap_does_not_credit_full_error_recovery():
    predictions = np.array([[1, 0], [0, 1]])
    labels, stops = np.array([0, 0]), np.array([0, 0])
    assert gap_losses(predictions, labels, stops).tolist() == [True, False]
    assert (predictions[:, -1] == labels).mean() == (predictions[:, 0] == labels).mean()


def test_screening_selects_first_valid_grid_value():
    conf = np.array([[.9, 1], [.8, 1], [.7, 1], [.6, 1], [.5, 1], [.4, 1]])
    preds = np.array([[0, 0], [1, 0], [0, 0], [1, 0], [0, 0], [0, 1]])
    candidate = candidate_screening(conf, preds, np.zeros(6), alpha=.2, grid_step=.1)
    np.testing.assert_allclose(candidate, [.9, 0])


def test_fixed_sequence_stops_on_first_rejected_candidate():
    n = 500
    confidence, predictions = np.ones((n, 3)), np.zeros((n, 3), dtype=int)
    predictions[:, 0] = 1
    predictions[:10, 1] = 1
    chosen, audit = fixed_sequence_test(confidence, predictions, np.zeros(n), [.5, .5, .5], .1, .025)
    assert np.isinf(chosen[0])
    np.testing.assert_allclose(chosen[1:], [.5, .5])
    assert [row["accepted"] for row in audit] == [True, True, False]
    assert stop_indices(confidence, chosen).tolist() == [1] * n


def test_empty_accumulated_group_is_not_zero_risk_evidence():
    confidence, predictions = np.ones((500, 3)), np.zeros((500, 3), dtype=int)
    chosen, audit = fixed_sequence_test(confidence, predictions, np.zeros(500), [0, np.inf, 0], .03, .025)
    assert np.isinf(chosen[:2]).all()
    assert audit[-1]["checks"][0]["n"] == 0
    assert audit[-1]["accepted"] is False


def test_no_evidence_full_only_fallback_and_json_roundtrip():
    chosen, _ = fixed_sequence_test(np.ones((1, 3)), np.zeros((1, 3)), np.zeros(1), np.zeros(3), .03, .025)
    assert np.isinf(chosen).all()
    assert serialize_thresholds(chosen) == [None, None, None]
    assert np.isinf(deserialize_thresholds(serialize_thresholds(chosen))).all()
    assert stop_indices(np.ones((1, 3)), chosen).item() == 2


def test_validation_partitions_exhaustive_disjoint_and_reproducible():
    parts = validation_partitions(100, 20, 40, 40, 52)
    np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(100))
    again = validation_partitions(100, 20, 40, 40, 52)
    for name in parts:
        np.testing.assert_array_equal(parts[name], again[name])
    with pytest.raises(ValueError):
        validation_partitions(100, 21, 40, 40, 52)


def test_kd_matches_manual_masked_kl_and_detaches_teacher():
    torch.manual_seed(2)
    logits = torch.randn(2, 4, 3, requires_grad=True)
    teacher = torch.randn(2, 3, requires_grad=True)
    lengths, labels = torch.tensor([2, 4]), torch.tensor([0, 2])
    loss, ce, kd = dense_kd_loss(logits, lengths, labels, teacher, .5, 2.)
    terms, ces = [], []
    for i, length in enumerate(lengths):
        target = (teacher[i].detach()/2).softmax(-1)
        for t in range(length):
            terms.append((target * (target.log() - (logits[i, t]/2).log_softmax(-1))).sum()*4)
            ces.append(-logits[i, t].log_softmax(-1)[labels[i]])
    torch.testing.assert_close(kd, torch.stack(terms).mean())
    torch.testing.assert_close(ce, torch.stack(ces).mean())
    torch.testing.assert_close(loss, ce + .5*kd)
    loss.backward()
    assert teacher.grad is None
    assert torch.count_nonzero(logits.grad[0, 2:]) == 0
    assert torch.count_nonzero(logits.grad[0, :2]) > 0


@pytest.mark.parametrize("mode", ["recompute", "cache"])
@torch.inference_mode()
def test_duplicate_prefix_can_stop_at_later_policy_time_without_extra_compute(mode):
    torch.manual_seed(0)
    model = TransformerClassifier(3, d_model=8, n_layers=1, n_heads=2, dim_feedforward=16).eval()
    points, cache = torch.randn(1, 2, 3), model.init_kv_cache()
    observed = prefix_lengths(torch.tensor([2]), [.1,.2,.3,.4,.5,.6,.7,.8,.9,1.])[0].numpy()
    thresholds = np.array([np.inf, 0.] + [np.inf]*8)
    stop, _, _, _, processed, calls, cost = run_policy(model, points, observed, thresholds, mode, cache)
    assert (stop, processed, calls) == (1, 1, 1)
    assert cost == forward_flops(model, 1)


def test_auc_is_defined_separately_from_discrete_mean():
    logits = np.zeros((2, 10, 2), dtype=np.float32)
    logits[:, :, 0] = 10
    result = classification_metrics(logits, np.zeros(2, dtype=int), np.arange(1, 11)/10)
    assert result["mean_10_fractions"] == 1.
    assert result["progressive_auc_0.1_to_1.0"] == pytest.approx(.9)
    assert result["normalized_progressive_auc"] == pytest.approx(1.)


def synthetic_training_config():
    return {"seed": 2, "model": {"type": "transformer", "d_model": 8, "n_layers": 1,
            "n_heads": 2, "dim_feedforward": 16, "max_len": 10, "dropout": .2},
            "train": {"lr": .001, "weight_decay": .05, "batch_size": 4, "epochs": 2,
                      "warmup_steps": 1, "amp": False, "log_every": 2, "grad_clip": 1., "checkpoint_every": 1},
            "eval": {"fractions": [.1, .5, 1.]}, "study": {"kd_weight": .5, "kd_temperature": 2.}}


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_resume_mid_epoch_matches_uninterrupted_dropout_training(tmp_path, monkeypatch, device):
    import qd.study_train as training
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(47)
    split = SketchSplit(torch.randint(-5, 5, (12, 8, 3), generator=generator, dtype=torch.int16),
                        torch.tensor([8]*12), torch.tensor([0, 1, 2]*4), 3.).to(device)
    cfg, meta = synthetic_training_config(), {"classes": ["a", "b", "c"], "scale": 3.}
    targets = tmp_path / "teacher.npy"
    np.save(targets, np.random.default_rng(1).normal(size=(12, 3)).astype(np.float32))
    train_arm(cfg, "kd", split, split, meta, tmp_path / "straight", teacher_targets=targets)
    save = training.atomic_torch
    interrupted = False

    def save_and_interrupt(path, value):
        nonlocal interrupted
        save(path, value)
        if Path(path).name == "last.pt" and value["state"]["step"] == 2 and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic power interruption")

    monkeypatch.setattr(training, "atomic_torch", save_and_interrupt)
    with pytest.raises(RuntimeError, match="power interruption"):
        train_arm(cfg, "kd", split, split, meta, tmp_path / "resumed", teacher_targets=targets)
    monkeypatch.setattr(training, "atomic_torch", save)
    train_arm(cfg, "kd", split, split, meta, tmp_path / "resumed", teacher_targets=targets)
    first = torch.load(tmp_path/"straight/kd/last.pt", weights_only=True)
    second = torch.load(tmp_path/"resumed/kd/last.pt", weights_only=True)
    for key in first["model"]:
        torch.testing.assert_close(first["model"][key], second["model"][key], atol=0, rtol=0)
    assert first["state"]["history"] == second["state"]["history"]
    assert first["state"]["step"] == second["state"]["step"] == 6
    assert len(list((tmp_path/"resumed/kd/checkpoints").glob("*.pt"))) == 2
    assert not list(tmp_path.rglob("*.tmp"))


def test_resume_rejects_config_changes(tmp_path):
    cfg, meta = synthetic_training_config(), {"classes": ["a", "b", "c"], "scale": 3.}
    split = SketchSplit(torch.zeros(4, 8, 3, dtype=torch.int16), torch.tensor([8]*4), torch.arange(4)%3, 3.)
    train_arm(cfg, "baseline", split, split, meta, tmp_path)
    changed = copy.deepcopy(cfg)
    changed["train"]["lr"] *= 2
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        train_arm(changed, "baseline", split, split, meta, tmp_path)


def test_small_artifact_pipeline_including_final_cost_audit(tmp_path):
    from qd.agc import calibrate
    from qd.evaluate_cache import empty_records
    from qd.study_common import atomic_json, sha256
    from qd.study_evaluate import (atomic_npz, calibrate_arm, collect_traces, summarize_policy)
    from qd.study_report import build_report
    from qd.study_train import teacher_cache
    torch.set_num_threads(1)
    cfg = synthetic_training_config()
    cfg["data"] = {"classes": ["a", "b", "c"]}
    cfg["eval"].update(fractions=[i/10 for i in range(1,11)], threshold=.9, modes=["recompute", "cache"])
    cfg["study"].update(expected_valid=12, expected_test=12, teacher_batch_size=4,
                        model_selection_size=4, screening_size=4, calibration_size=4,
                        partition_seed=37, agc_alpha=.1, agc_delta_family=.05, agc_grid_step=.1,
                        bootstrap_repeats=20, bootstrap_seed=37)
    generator = torch.Generator().manual_seed(55)
    split = SketchSplit(torch.randint(-3, 3, (12, 8, 3), generator=generator, dtype=torch.int16),
                        torch.tensor([8]*12), torch.tensor([0, 1, 2]*4), 3.)
    meta = {"classes": cfg["data"]["classes"], "scale": 3.}
    parts = validation_partitions(12,4,4,4,37)
    baseline = train_arm(cfg, "baseline", split, split, meta, tmp_path)
    targets = teacher_cache(baseline, split, tmp_path/"teacher_targets", cfg, tmp_path)
    assert np.load(targets).shape == (12,3)
    kd = train_arm(cfg,"kd",split,split,meta,tmp_path,teacher_targets=targets)
    labels = split.labels.numpy()
    observations = prefix_lengths(split.lengths,cfg["eval"]["fractions"]).numpy()
    for arm, checkpoint in (("baseline",baseline),("kd",kd)):
        valid = collect_traces(checkpoint,split,np.arange(12),cfg,tmp_path/arm/"valid_traces.npz",tmp_path,"toy_valid")
        policy = calibrate_arm(valid,parts,cfg,checkpoint,tmp_path/arm/"agc_policy.json")
        collect_traces(checkpoint,split,np.arange(12),cfg,tmp_path/arm/"test_traces.npz",tmp_path,"toy_test")
        model=TransformerClassifier(3,d_model=8,n_layers=1,n_heads=2,dim_feedforward=16,max_len=10,dropout=.2).eval()
        model.load_state_dict(torch.load(checkpoint,weights_only=True)["model"])
        cache=model.init_kv_cache()
        raw={"labels":labels,"lengths":split.lengths.numpy(),"fractions":np.asarray(cfg["eval"]["fractions"])}
        summaries={}
        for name,thresholds in (("fixed",np.full(10,.9)),("agc",deserialize_thresholds(policy["thresholds"]))):
            for mode in ("recompute","cache"):
                key=f"{name}_{mode}"
                record=empty_records(12)
                for row in range(12):
                    with torch.inference_mode():
                        values=run_policy(model,split.batch(torch.tensor([row]))[0],observations[row],thresholds,mode,cache)
                    for field,value in zip(record,values):
                        record[field][row]=value
                raw.update({f"{key}_{field}":value for field,value in record.items()})
                summaries[key]={**summarize_policy(record,labels,cfg["eval"]["fractions"]),"harmful_gap":0.}
        cost_dir=tmp_path/arm/"test_costs"
        atomic_npz(cost_dir/"records.npz",**raw)
        atomic_json(cost_dir/"costs.json",{"checkpoint_sha256":sha256(checkpoint),"conditions":summaries})
    result=build_report(tmp_path,cfg)
    assert result["audit"] == "PASS"
    assert len(result["conditions"]) == 8
    assert len(result["curves"]["kd"]["by_fraction"]) == 10
    assert (tmp_path/"report.html").stat().st_size > 10000
    assert (tmp_path/"stopping_results.csv").exists()
    # Corrupt a raw cost: the independent audit must reject the result.
    from qd.study_report import audit_cost_records
    key="fixed_cache"
    raw[key+"_cumulative_flops"][0] += 1
    with pytest.raises(AssertionError):
        audit_cost_records(raw,cfg,key)
