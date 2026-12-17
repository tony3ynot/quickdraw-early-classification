"""Build an offline HTML report and exportable figures from completed evaluation."""
from __future__ import annotations

import argparse
import base64
import html
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qd.report_audit import audit_and_methods
from qd.cache_report import load_cache_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.run_dir
    result = json.loads((output / "eval_test.json").read_text(encoding="utf-8"))
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    raw = np.load(output / "predictions_test.npz")
    metric = result["early_stopping"]["modes"]["recompute"]
    classes = result["info"]["classes"]
    methods, audit = audit_and_methods(output, result, raw, history)
    cached_result = load_cache_result(output, audit["input_sha256"]["best.pt"])
    if cached_result is not None:
        audit["cache_evaluation"] = {
            "status": cached_result["report_audit"], "agreement": cached_result["agreement"],
            "checkpoint_sha256": cached_result["info"]["checkpoint_sha256"],
        }
        (output / "report_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 140})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    fractions = np.array(result["fractions"]) * 100
    axes[0, 0].plot(fractions, np.array(result["accuracy_by_fraction"]) * 100,
                     "o-", label="4-layer Transformer")
    axes[0, 0].set(xlabel="Observed sketch (%)", ylabel="Accuracy (%)",
                     title="Accuracy at each observation point", xticks=fractions)
    axes[0, 0].legend()
    epochs = [h["epoch"] for h in history]
    axes[0, 1].plot(epochs, [h["mean_acc"] * 100 for h in history], label="Mean over 10 fractions")
    axes[0, 1].plot(epochs, [h["final_acc"] * 100 for h in history], label="100% sketch")
    axes[0, 1].axvline(result["info"]["checkpoint_epoch"], color="gray", linestyle=":", label="Best epoch")
    axes[0, 1].set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="Validation history")
    axes[0, 1].legend()
    axes[1, 0].bar(fractions, [d["share"] * 100 for d in metric["stop_distribution"]], width=7)
    axes[1, 0].set(xlabel="Stopping observation (%)", ylabel="Sketches (%)",
                     title="Stopping-time distribution", xticks=fractions)
    positions = np.arange(len(classes))
    axes[1, 1].barh(positions - .18, [d["stopping_accuracy"] * 100 for d in metric["per_class"]],
                      height=.35, label="Stopping accuracy")
    axes[1, 1].barh(positions + .18, [d["mean_earliness"] * 100 for d in metric["per_class"]],
                      height=.35, label="Observed fraction")
    axes[1, 1].set(yticks=positions, yticklabels=classes, xlabel="Percent",
                     title="Per-class results", xlim=(0, 105))
    axes[1, 1].invert_yaxis()
    axes[1, 1].tick_params(axis="y", labelsize=8)
    axes[1, 1].legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, fontsize=8)
    figure_path = output / "results_overview.png"
    fig.savefig(figure_path)
    plt.close(fig)

    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (raw["labels"], raw["recompute_pred"]), 1)
    normalized = confusion / confusion.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    im = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=positions, xticklabels=classes, yticks=positions, yticklabels=classes,
           xlabel="Predicted class", ylabel="True class", title="Confusion matrix at stopping time")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", rotation_mode="anchor")
    for i in positions:
        for j in positions:
            if normalized[i, j] >= .025:
                ax.text(j, i, f"{normalized[i, j] * 100:.0f}", ha="center", va="center",
                        color="white" if normalized[i, j] > .5 else "black", fontsize=7)
    fig.colorbar(im, ax=ax, label="Fraction of true class")
    confusion_path = output / "confusion_matrix.png"
    fig.savefig(confusion_path)
    plt.close(fig)

    details = {
        "metrics": metric,
        "test_accuracy_by_observation": [
            {"observation": fraction, "test_accuracy": accuracy}
            for fraction, accuracy in zip(result["fractions"], result["accuracy_by_fraction"])
        ],
        "measurement_scope": {
            "measured_mode": "recompute", "kv_cache_measured": cached_result is not None,
            "optimized_sequential_inference_measured": cached_result is not None,
            "global_optimality_claimed": False,
            "rasterization": "not_applicable_vector_input", "drawing_time_included": False,
            "flops_per_mac": 1,
            "comparison_requirement": "same device, batch size, precision, timing boundaries, and operation-count convention",
        },
        "confusion_matrix_counts": confusion.tolist(), "audit": audit,
    }
    if cached_result is not None:
        details["paired_cache_evaluation"] = cached_result
    (output / "report_details.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    legacy_comparison = output / "comparison.json"
    if legacy_comparison.exists():
        legacy_comparison.unlink()

    rows = [
        ("Stopping Accuracy ↑", f"{metric['stopping_accuracy']:.2%}"),
        ("Mean Earliness ↓ (관찰한 비율)", f"{metric['mean_earliness']:.2%}"),
        ("Cumulative FLOPs ↓", f"{metric['cumulative_flops_mean'] / 1e6:.2f} M / 스케치"),
        ("Cumulative Latency ↓", f"{metric['cumulative_latency_ms']['mean']:.2f} ms / 스케치"),
        ("Parameters", f"{result['info']['n_params']:,}"),
        ("Accuracy at 100% sketch", f"{result['single_pass']['accuracy']:.2%}"),
    ]
    table_rows = "".join("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    def inline_image(path):
        return f'<img alt="{html.escape(path.stem)}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'

    methods_html, methods_md = [], []
    for title, entries in methods:
        methods_html.append(f"<h2>{html.escape(title)}</h2><table><thead><tr><th>항목</th><th>내용</th></tr></thead><tbody>")
        methods_html.extend("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in entries)
        methods_html.append("</tbody></table>")
        methods_md.extend([f"## {title}", "", "| 항목 | 내용 |", "|---|---|"])
        methods_md.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in entries)
        methods_md.append("")
    methods_html = "".join(methods_html)
    extra_rows = [
        ("진행률 평균 정확도", f"{np.mean(result['accuracy_by_fraction']):.2%}"),
        ("누적 Latency 중앙값 / p95", f"{metric['cumulative_latency_ms']['median']:.2f} / {metric['cumulative_latency_ms']['p95']:.2f} ms"),
        ("평균 예측 횟수", f"{metric['mean_readouts']:.5f}회 / 스케치"),
        ("평균 처리 점 수", f"{metric['mean_points_processed']:.5f}점 / 스케치; 반복 prefix 포함"),
        ("Threshold 도달 비율", f"{metric['stopped_by_threshold_rate']:.2%}; 100% 시점 도달 포함"),
        ("Threshold 미도달 강제 확정", f"{1-metric['stopped_by_threshold_rate']:.2%}"),
        ("완성 스케치 1회 추론", f"정확도 {result['single_pass']['accuracy']:.2%}, {result['single_pass']['flops_mean']/1e6:.2f} M, {result['single_pass']['latency_ms_mean']:.2f} ms"),
    ]
    extra_html = "<table><thead><tr><th>항목</th><th>결과</th></tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>" for row in extra_rows) + "</tbody></table>"
    curve_rows = [(f"{fraction:.0%}", f"{accuracy:.2%}")
                  for fraction, accuracy in zip(result["fractions"], result["accuracy_by_fraction"])]
    curve_note = (f"Test 50,000개 전체, 선정 체크포인트 epoch {result['info']['checkpoint_epoch']}, "
                  "조기 정지 없이 각 관찰 시점의 분류 정확도 산출. Validation 진행률 평균과 별도 지표.")
    curve_md = ["## Test 진행률별 Accuracy", "", curve_note, "",
                "| Observation | Test Accuracy |", "|---|---|"]
    curve_md.extend("| " + " | ".join(row) + " |" for row in curve_rows)
    curve_html = ("<table><thead><tr><th>Observation</th><th>Test Accuracy</th></tr></thead><tbody>"
                  + "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in curve_rows)
                  + "</tbody></table>")
    scope_rows = [
        ("모델 자체의 분류 성능", "동일 데이터·분할·관찰 시점·정지 정책에서 비교 가능"),
        ("Recompute 기반 FLOPs / Latency", f"측정값 {metric['cumulative_flops_mean']/1e6:.2f} M / {metric['cumulative_latency_ms']['mean']:.2f} ms; GPU·batch size·정밀도·시간 측정 범위의 동일 조건 필요"),
        ("Cache 기반 FLOPs / Latency", "미측정; KV cache를 활용한 최적화된 순차 추론 성능 평가 미포함"),
        ("입력 영상화 비용", "해당 없음; stroke-3 벡터 시퀀스 직접 입력"),
        ("실제 그리는 시간 포함", "제외; 모델 호출·추론·결과 읽기의 시간만 누적"),
        ("현재 비용의 해석", "Recompute 실행 비용; Transformer의 최적화된 순차 추론 비용으로의 일반화 제외"),
    ]
    scope_note = ("계산 효율의 두 관점: 공통 재추론(Recompute)과 계산 재사용(Cache)의 구분. "
                  "현재 보고값은 Recompute 관점의 측정 결과.")
    cache_md, cache_html = [], ""
    if cached_result is not None:
        rec, kv = (cached_result["modes"][mode] for mode in ("recompute", "cache"))
        scope_rows[2] = ("Cache 기반 FLOPs / Latency", f"실측 {kv['cumulative_flops_mean']/1e6:.2f} M / {kv['cumulative_latency_ms']['mean']:.2f} ms; 관찰 시점별 새 점 묶음 처리 및 층별 K/V 재사용")
        scope_rows[-1] = ("현재 비용의 해석", "기존 Recompute 측정과 별도 동일 세션의 Recompute·KV cache 쌍별 측정; 구현별 비용이며 전역 최적 성능 주장 제외")
        scope_note = "계산 효율의 두 관점: 기존 Recompute 기록 유지 및 동일 L4 세션에서 Recompute·KV cache 교대 순서 측정."
        cache_rows = [
            ("Stopping Accuracy", f"{rec['stopping_accuracy']:.2%}", f"{kv['stopping_accuracy']:.2%}"),
            ("Mean Earliness", f"{rec['mean_earliness']:.2%}", f"{kv['mean_earliness']:.2%}"),
            ("Cumulative FLOPs", f"{rec['cumulative_flops_mean']/1e6:.2f} M", f"{kv['cumulative_flops_mean']/1e6:.2f} M"),
            ("Cumulative Latency", f"{rec['cumulative_latency_ms']['mean']:.2f} ms", f"{kv['cumulative_latency_ms']['mean']:.2f} ms"),
        ]
        agreement = cached_result["agreement"]
        cache_notes = [
            "동일 체크포인트·test 50,000개·FP32·batch size 1·CPU threads 2; 샘플별 실행 순서 교대.",
            f"예측·정지 시점 동시 일치율 {agreement['same_stop_and_prediction']:.3%}; 불일치 {agreement['mismatch_count']}개.",
            "Cache 단위: 직전 관찰 시점 이후의 새 점을 묶어서 처리; 매 층의 K/V 저장 및 재사용.",
            f"정적 cache 용량 {cached_result['protocol']['cache_allocated_bytes']:,} bytes; 최초 할당 및 스케치별 길이 초기화의 시간 제외, K/V 갱신 시간 포함.",
            "Cache 청크 비용: 3Qd+L(4Qd²+2Q(P+Q)d+2Qd·d_ff)+dC; P=과거 점 수, Q=새 점 수; MAC=1 및 dense 직사각형 attention 기준.",
            f"Validation prefix 검증 {cached_result['prefix_verification']['samples']:,}개 스케치, 최대 logit 오차 {cached_result['prefix_verification']['max_abs_logit_error']:.3g}.",
        ]
        cache_md = ["## 동일 세션 Recompute·KV cache 비용 평가", "", *["- " + note for note in cache_notes], "",
                    "| 지표 | Recompute | KV cache |", "|---|---|---|"]
        cache_md.extend("| " + " | ".join(row) + " |" for row in cache_rows)
        cache_html = ("<h2>동일 세션 Recompute·KV cache 비용 평가</h2>" + "".join(f"<p>{html.escape(note)}</p>" for note in cache_notes)
                      + "<table><thead><tr><th>지표</th><th>Recompute</th><th>KV cache</th></tr></thead><tbody>"
                      + "".join("<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>" for row in cache_rows)
                      + "</tbody></table>")
    mac_note = ("FLOPs 집계 기준: 1 MAC = 1 FLOP. 1 MAC = 2 FLOPs 기준 도구의 출력과 직접 비교 제외; "
                "집계 단위 및 연산 포함·제외 범위 통일 후 비교.")
    scope_md = ["## 계산 효율의 해석 및 비교 범위", "", scope_note, "",
                "| 비교 항목 | 현재 Transformer |", "|---|---|"]
    scope_md.extend("| " + " | ".join(row) + " |" for row in scope_rows)
    scope_md.extend(["", mac_note])
    scope_html = ("<table><thead><tr><th>비교 항목</th><th>현재 Transformer</th></tr></thead><tbody>"
                  + "".join("<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>" for row in scope_rows)
                  + "</tbody></table>")
    class_md = ["## 클래스별 결과", "", "| 클래스 | 표본 수 | Stopping Accuracy | Mean Earliness |", "|---|---|---|---|"]
    class_md.extend(f"| {entry['class']} | {entry['n']} | {entry['stopping_accuracy']:.2%} | {entry['mean_earliness']:.2%} |" for entry in metric["per_class"])
    distribution_md = ["## 정지 시점 분포", "", "| 정지 시점 | 비율 | 해당 표본 정확도 |", "|---|---|---|"]
    distribution_md.extend(f"| {entry['fraction']:.0%} | {entry['share']:.2%} | " + ("—" if entry["accuracy"] is None else f"{entry['accuracy']:.2%}") + " |" for entry in metric["stop_distribution"])
    markdown = ["# QuickDraw 4-layer Causal Transformer 실험 결과", "", "## 최종 평가 결과", "", "| 지표 | 결과 |", "|---|---|"]
    markdown.extend("| " + " | ".join(row) + " |" for row in rows)
    markdown.extend(["", *curve_md, "", *scope_md, "", *cache_md, "", *methods_md, "## 추가 결과", "", "| 항목 | 결과 |", "|---|---|"])
    markdown.extend("| " + " | ".join(row) + " |" for row in extra_rows)
    markdown.extend(["", "![학습·평가 차트](results_overview.png)", "", *distribution_md,
                     "", *class_md, "", "![정지 시점 혼동 행렬](confusion_matrix.png)", "",
                     "출처: https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset", ""])
    (output / "eval_test.md").write_text("\n".join(markdown), encoding="utf-8")
    report = f"""<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>QuickDraw 4-layer Causal Transformer 실험 결과</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;color:#182638}}
h1,h2{{line-height:1.3}}h2{{margin-top:42px}}table{{border-collapse:collapse;width:100%;margin:24px 0;font-size:14px}}th,td{{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #dce2e8}}td:first-child{{min-width:165px}}th{{background:#edf3f9}}img{{width:100%;height:auto}}code{{background:#edf3f9;padding:2px 5px;overflow-wrap:anywhere}}small{{color:#526477}}@media(max-width:650px){{body{{padding:0 12px}}h1{{font-size:24px}}}}@media print{{img{{break-inside:avoid}}}}</style>
<h1>QuickDraw 4-layer Causal Transformer 실험 결과</h1>
<p>20개 클래스 부분 스케치 분류 · Uniform Dense CE 학습 · Confidence 0.90 기반 조기 예측</p>
<h2>최종 평가 결과</h2>
<table><thead><tr><th>지표</th><th>결과</th></tr></thead><tbody>{table_rows}</tbody></table>
<p><small>누적 지표: 정지까지의 스케치별 비용 합산 후 test 50,000개 평균. FLOPs: MAC=1 기준 dense 연산량 추정.</small></p>
<h2>Test 진행률별 Accuracy</h2><p>{html.escape(curve_note)}</p>{curve_html}
<h2>계산 효율의 해석 및 비교 범위</h2><p>{html.escape(scope_note)}</p>{scope_html}
<p><strong>{html.escape(mac_note)}</strong></p>
{cache_html}
{methods_html}
<h2>추가 결과</h2>{extra_html}
<h2>학습과 조기 분류 결과</h2>{inline_image(figure_path)}
<h2>정지 시점의 혼동 행렬</h2>{inline_image(confusion_path)}
<h2>출처·재현 기록</h2>
<p>데이터 출처: <a href="https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset">Google QuickDraw / Sketch-RNN 공식 데이터셋 안내</a></p>
<p>원시 결과: eval_test.json · predictions_test.npz · history.json · train_summary.json · report_audit.json</p>
<p>측정 소스: <code>{html.escape(result['info']['source_commit'])}</code></p>
</html>"""
    report = report.replace("td:first-child", "td{overflow-wrap:anywhere}td:first-child")
    (output / "report.html").write_text(report, encoding="utf-8")
    names = ("best.pt", "last.pt", "eval_test.json", "report.html", "eval_test.md", "report_audit.json")
    (output / "artifact_sha256.txt").write_text("".join(
        f"{hashlib.sha256((output / name).read_bytes()).hexdigest()}  {name}\n" for name in names), encoding="utf-8")
    print(f"Report saved: {output / 'report.html'}")


if __name__ == "__main__":
    main()
