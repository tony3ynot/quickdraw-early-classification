"""Automatically audited tables, paired intervals, and standalone study report."""
from __future__ import annotations

import base64
import csv
import html
from pathlib import Path

import numpy as np

from qd.agc import deserialize_thresholds, stop_indices
from qd.study_common import atomic_json, read_json, sha256


def classification_metrics(logits, labels, fractions, predictions=None, confidence=None):
    logits = logits.astype(np.float64)
    exp = np.exp(logits - logits.max(-1, keepdims=True))
    probs = exp / exp.sum(-1, keepdims=True)
    predictions = probs.argmax(-1) if predictions is None else predictions
    confidence = probs.max(-1) if confidence is None else confidence
    correct = predictions == labels[:, None]
    rows = []
    one_hot = np.eye(probs.shape[-1])[labels]
    for t, fraction in enumerate(fractions):
        ece = 0.
        for lower in np.linspace(0, 1, 16)[:-1]:
            upper = lower + 1/15
            mask = (confidence[:, t] >= lower) & ((confidence[:, t] < upper) if upper < .999999 else (confidence[:, t] <= 1))
            if mask.any():
                ece += mask.mean() * abs(correct[mask, t].mean() - confidence[mask, t].mean())
        rows.append({"observation": float(fraction), "accuracy": float(correct[:, t].mean()),
                     "nll": float(-np.log(np.maximum(probs[np.arange(len(labels)), t, labels], 1e-300)).mean()),
                     "brier": float(((probs[:, t] - one_hot) ** 2).sum(-1).mean()), "ece_15_bins": float(ece)})
    accuracy = np.array([row["accuracy"] for row in rows])
    # Define the integration interval explicitly: observations start at 10%.
    area = float(np.trapezoid(accuracy, fractions))
    return {"by_fraction": rows, "mean_10_fractions": float(accuracy.mean()),
            "mean_acc_10_to_30": float(accuracy[:3].mean()),
            "progressive_auc_0.1_to_1.0": area,
            "normalized_progressive_auc": area / (fractions[-1] - fractions[0])}


def paired_bootstrap(values, repeats, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty((repeats, values.shape[1]))
    for start in range(0, repeats, 20):
        end = min(start + 20, repeats)
        sample = rng.integers(0, len(values), size=(end - start, len(values)))
        means[start:end] = values[sample].mean(axis=1)
    return {"point": values.mean(0).tolist(), "lower_95": np.percentile(means, 2.5, axis=0).tolist(),
            "upper_95": np.percentile(means, 97.5, axis=0).tolist(), "repeats": repeats,
            "scope": "Paired test-sample resampling, not training-seed or repeated-hardware uncertainty"}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_cost_records(record, cfg, key):
    """Independent vectorized operation count, including duplicate-prefix rules."""
    lengths = record["lengths"]
    fractions = np.asarray(cfg["eval"]["fractions"])
    stops = record[key+"_stop_index"]
    assert stops.min() >= 0 and stops.max() < len(fractions)
    observed = np.ceil(lengths[:, None]*fractions[None, :] - 1e-9).astype(np.int64).clip(1, None)
    past = np.c_[np.zeros(len(lengths), dtype=np.int64), observed[:, :-1]]
    query = observed-past
    executed = (query > 0) & (np.arange(len(fractions))[None, :] <= stops[:, None])
    mc = cfg["model"]
    d, layers, ff, classes = mc["d_model"], mc["n_layers"], mc["dim_feedforward"], len(cfg["data"]["classes"])
    work = query if key.endswith("_cache") else observed
    costs = 3*work*d + layers*(4*work*d*d + 2*work*observed*d + 2*work*d*ff) + d*classes
    np.testing.assert_array_equal((costs*executed).sum(1), record[key+"_cumulative_flops"])
    np.testing.assert_array_equal(executed.sum(1), record[key+"_n_readouts"])
    np.testing.assert_array_equal((work*executed).sum(1), record[key+"_points_processed"])
    assert np.isfinite(record[key+"_latency"]).all() and (record[key+"_latency"] >= 0).all()


def build_report(root, cfg):
    root = Path(root)
    fractions = np.asarray(cfg["eval"]["fractions"])
    curves, costs, records, calibrations, training = {}, {}, {}, {}, {}
    rows, curve_rows, conditions = [], [], {}
    for arm, first in (("baseline", 0), ("kd", 2)):
        arm_dir = root / arm
        training[arm] = read_json(arm_dir / "training_complete.json")
        calibrations[arm] = read_json(arm_dir / "agc_policy.json")
        costs[arm] = read_json(arm_dir / "test_costs" / "costs.json")
        if costs[arm]["checkpoint_sha256"] != training[arm]["best_sha256"]:
            raise AssertionError("Report/checkpoint mismatch")
        with np.load(arm_dir / "test_traces.npz") as traces:
            labels = traces["labels"]
            assert len(labels) == cfg["study"]["expected_test"]
            assert np.array_equal(traces["indices"], np.arange(len(labels)))
            curves[arm] = classification_metrics(traces["logits"], labels, fractions,
                                                 traces["predictions"], traces["confidence"])
            for row in curves[arm]["by_fraction"]:
                curve_rows.append({"backbone": arm, **row})
        with np.load(arm_dir / "test_costs" / "records.npz") as raw:
            records[arm] = {key: raw[key] for key in raw.files}
        assert np.array_equal(records[arm]["labels"], labels)
        for policy, offset in (("fixed", 0), ("agc", 1)):
            name = f"T{first+offset}"
            for mode in cfg["eval"]["modes"]:
                key = f"{policy}_{mode}"
                audit_cost_records(records[arm], cfg, key)
                summary = costs[arm]["conditions"][key]
                actual_acc = float((records[arm][key+"_pred"] == labels).mean())
                actual_early = float(fractions[records[arm][key+"_stop_index"]].mean())
                assert abs(actual_acc - summary["stopping_accuracy"]) < 1e-12
                assert abs(actual_early - summary["mean_earliness"]) < 1e-12
                row = {"condition": name, "backbone": arm, "policy": policy, "inference": mode,
                       **{field: summary[field] for field in ("stopping_accuracy", "mean_earliness",
                           "mean_cumulative_flops", "mean_cumulative_latency_ms", "harmful_gap", "n")}}
                rows.append(row)
                if mode == "recompute":
                    conditions[name] = np.column_stack((records[arm][key+"_pred"] == labels,
                                                        fractions[records[arm][key+"_stop_index"]]))
    assert training["baseline"]["initial_parameter_sha256"] == training["kd"]["initial_parameter_sha256"]
    assert np.array_equal(records["baseline"]["labels"], records["kd"]["labels"])
    deltas = {}
    for before, after in (("T0", "T1"), ("T0", "T2"), ("T1", "T3"), ("T2", "T3")):
        deltas[f"{after}_minus_{before}"] = paired_bootstrap(conditions[after]-conditions[before],
            cfg["study"]["bootstrap_repeats"], cfg["study"]["bootstrap_seed"])
    result = {"conditions": rows, "curves": curves, "calibrations": calibrations, "measurement": costs,
              "paired_deltas_accuracy_earliness": deltas, "training": training,
              "audit": "PASS", "single_training_seed": cfg["seed"]}
    atomic_json(root / "results.json", result)
    write_csv(root / "stopping_results.csv", rows)
    write_csv(root / "accuracy_by_observation.csv", curve_rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for arm, color in (("baseline", "#2563eb"), ("kd", "#d97706")):
        axes[0].plot(fractions*100, [r["accuracy"]*100 for r in curves[arm]["by_fraction"]],
                     marker="o", color=color, label=arm.upper())
    axes[0].set(xlabel="Observed sketch (%)", ylabel="Test accuracy (%)", title="Progressive classification")
    axes[0].legend()
    for row in rows:
        if row["inference"] == "recompute":
            axes[1].scatter(row["mean_earliness"]*100, row["stopping_accuracy"]*100, s=70)
            axes[1].annotate(row["condition"], (row["mean_earliness"]*100, row["stopping_accuracy"]*100),
                             xytext=(5, 5), textcoords="offset points")
    axes[1].set(xlabel="Mean observed sketch (%)", ylabel="Stopping accuracy (%)", title="Stopping trade-off")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.savefig(root / "study_results.png", dpi=180)
    plt.close(fig)
    sc = cfg["study"]
    text = ["# Transformer AGC + KD 추가 실험", "", "공식 QuickDraw 20개 클래스, train 1,400,000 / valid 50,000 / test 50,000 유지.", "",
            f"Validation 내부 분리: 모델 선택 {sc['model_selection_size']:,}, 후보 탐색 {sc['screening_size']:,}, 최종 보정 {sc['calibration_size']:,}. 무작위 분리 seed {sc['partition_seed']}.", "",
            "기존 validation 전체로 선택한 체크포인트의 보정 데이터 재사용 방지를 위한 Baseline 재학습. 기존 보고값과 별도의 통제 실험.", "",
            f"Baseline/KD 각각 {cfg['train']['epochs']} epoch, 동일 초기 가중치·배치 순서·optimizer·스케줄·모델 선택 규칙. KD Teacher는 새 Baseline의 best checkpoint 고정.", "",
            f"KD: 모든 유효 point에서 CE + {sc['kd_weight']} × T² KL(Teacher full / T || Student prefix / T), T={sc['kd_temperature']}. Student 무작위 초기화, Teacher gradient 차단. CVPR 2019 전체 방법의 재현이 아닌 full-to-partial logit KD 적용.", "",
            f"AGC: 논문 Algorithm 1/2, 양의 gap loss = full 정답 AND early 오답. alpha={sc['agc_alpha']:.3f}, 각 backbone delta={sc['agc_delta_family']/2:.3f}, 두 정책 전체 delta≤{sc['agc_delta_family']:.3f}. 후보 grid={sc['agc_grid_step']}.", "",
            "AGC 제어 대상: τ≤t로 누적된 정지 집단의 harmful gap. 개별 샘플·정확히 t에서 정지한 집단의 정확도 보장과 구분. i.i.d. calibration/deployment 가정과 독립 calibration 조건 적용. 공식 파일이 i.i.d. 모집단 표본이라는 가정 자체의 검증은 제외.", "",
            "전처리: upstream Sketch-RNN stroke-3, train 전체 dx/dy 공통 표준편차로 나눔, 평균 차감 없음, pen 유지. 우측 0 padding, 실제 길이 이외 loss 제외. 스케치별 미래 bbox/리샘플링/영상화/추가 augmentation 없음.", "",
            "관찰: 전체 point 수 × 10~100%의 ceil. 중복 prefix 추론 재사용, 시점별 정책 판단 유지. Fixed max-softmax≥0.9, 미충족 시 마지막 확정. Mean Earliness는 nominal 관찰 비율 평균.", "",
            "평가: L4, batch 1, FP32, TF32 off, CPU threads 2. Recompute/KV cache 각각 실제 정책 실행, 실행 순서 순환, 100 sketch warmup 제외. Latency는 모델·softmax/top1·결과 동기화·정지 비교 포함. 입력 로딩/전처리/실제 그리기 시간/cache 사전 할당·reset 제외.", "",
            "FLOPs: 1 MAC=1 FLOP, Linear·QK/AV·마지막 위치 head, bias/norm/GELU/softmax/PE/잔차/메모리 연산 제외. Dense masked/rectangular attention 기준. Cache 갱신 실행시간은 latency 포함. AGC 보정은 recompute 출력 기준, cache의 수치 차이와 실제 정지 불일치 수 별도 기록.", "",
            "|조건|추론|Stopping Accuracy|Mean Earliness|누적 FLOPs (M)|누적 Latency (ms)|", "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        text.append(f"|{row['condition']} {row['backbone']}+{row['policy']}|{row['inference']}|{row['stopping_accuracy']*100:.2f}%|{row['mean_earliness']*100:.2f}%|{row['mean_cumulative_flops']/1e6:.2f}|{row['mean_cumulative_latency_ms']:.2f}|")
    text += ["", "|Backbone|Best epoch|학습 시간 (h)|모델 선택 평가 시간 (h)|", "|---|---:|---:|---:|"]
    for arm in ("baseline", "kd"):
        item = training[arm]
        text.append(f"|{arm}|{item['best_epoch']}|{item['train_seconds']/3600:.3f}|{item['val_seconds']/3600:.3f}|")
    text += ["", "|Observation|Baseline AGC threshold|KD AGC threshold|", "|---|---:|---:|"]
    for index, fraction in enumerate(fractions):
        values = [calibrations[arm]["thresholds"][index] for arm in ("baseline", "kd")]
        rendered = ["∞" if value is None else f"{value:.3f}" for value in values]
        text.append(f"|{fraction:.0%}|{rendered[0]}|{rendered[1]}|")
    if (root/"protocol.json").exists():
        protocol = read_json(root/"protocol.json")
        text += ["", f"Train dx/dy 정규화 표준편차: {protocol['data_meta']['scale']:.15f}. Protocol fingerprint: {protocol['fingerprint']}."]
    text += ["", "|Observation|Baseline Test Accuracy|KD Test Accuracy|", "|---|---:|---:|"]
    for a, b in zip(curves["baseline"]["by_fraction"], curves["kd"]["by_fraction"]):
        text.append(f"|{a['observation']:.0%}|{a['accuracy']:.2%}|{b['accuracy']:.2%}|")
    text += ["", "Progressive AUC = 10~100% 정확도 곡선의 사다리꼴 적분, normalized AUC = AUC/0.9. 10개 시점 단순 평균 별도 기록. ECE(동일 폭 15 bins), NLL, Brier는 accuracy_by_observation.csv 저장.", "",
             "단일 학습 seed. 95% 구간은 test 샘플 paired bootstrap이며 학습 seed 변동·반복 GPU 측정 변동을 포함하지 않음. Test 기반 하이퍼파라미터 선택 없음. KD·AGC 개선 여부는 산출값으로 판단.", "",
             "[AGC 원 논문](https://proceedings.mlr.press/v235/ringel24a.html), [공식 AGC 코드](https://github.com/liranringel/etc), [KD](https://arxiv.org/abs/1503.02531), [full-to-partial 선행연구](https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_Progressive_Teacher-Student_Learning_for_Early_Action_Prediction_CVPR_2019_paper.html)"]
    (root / "report.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    # Self-contained HTML with semantic tables; no network or renderer dependency.
    blocks, table = [], []
    def flush_table():
        if table:
            blocks.append("<table>" + "".join(table) + "</table>")
            table.clear()
    for line in text:
        if line.startswith("|"):
            cells = line.strip("|").split("|")
            if all(set(cell.strip()) <= set("-:") for cell in cells):
                continue
            tag = "th" if not table else "td"
            table.append("<tr>"+"".join(f"<{tag}>{html.escape(cell)}</{tag}>" for cell in cells)+"</tr>")
        else:
            flush_table()
            if line.startswith("# "):
                blocks.append("<h1>"+html.escape(line[2:])+"</h1>")
            elif line:
                blocks.append("<p>"+html.escape(line)+"</p>")
    flush_table()
    encoded = base64.b64encode((root/"study_results.png").read_bytes()).decode("ascii")
    blocks.insert(1, '<img alt="Progressive accuracy and stopping trade-off" style="width:100%" src="data:image/png;base64,'+encoded+'">')
    (root / "report.html").write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Transformer AGC + KD</title><style>body{font:16px/1.7 system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#17212b}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:9px;border:1px solid #cbd5e1;text-align:right}th{background:#edf2fa}h1{font-size:28px}p{margin:18px 0}</style>'+"".join(blocks)+"</html>", encoding="utf-8")
    audit_files = [path for path in root.rglob("*") if path.is_file()
                   and path.suffix in (".json", ".csv", ".npz", ".html", ".md", ".yaml", ".png", ".pt")
                   and path.name not in ("manifest.json", "progress.json")]
    atomic_json(root / "manifest.json", {str(path.relative_to(root)): sha256(path) for path in sorted(audit_files)})
    return result
