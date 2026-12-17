"""Human-readable reports for measured GRU stopping-policy comparisons.

Rates remain fractions in comparison.json. Only presentation converts to percent.
Cached/offline predictions never supply a claimed latency measurement.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


MODES = {"recompute": "prefix 전체 재추론", "stream_chunk": "상태 재사용·새 점 묶음", "stream_token": "상태 재사용·한 점씩"}


def _plain(value):
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _pct(value, digits=2):
    return f"{100 * value:.{digits}f}%" if value is not None else "미측정"


def _number(value, digits=3, scale=1.0, unit=""):
    return f"{value / scale:.{digits}f}{unit}" if value is not None else "미측정"


def _escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows):
    result = ["| " + " | ".join(_escape(h) for h in headers) + " |",
              "|" + "---|" * len(headers)]
    result.extend("| " + " | ".join(_escape(v) for v in row) + " |" for row in rows)
    return "\n".join(result)


def _diagnostic(protocol):
    device = str(protocol.get("device", "cuda"))
    limited = protocol.get("limit") is not None or protocol.get("test_limit") is not None
    return bool(protocol.get("smoke") or protocol.get("smoke_only") or not device.startswith("cuda")
                or limited or protocol.get("full_test") is False or protocol.get("full_split") is False)


def _primary(condition):
    online = condition.get("online", {})
    for mode in ("stream_chunk", "recompute", "stream_token"):
        if mode in online:
            return online[mode], mode
    if online:
        mode = next(iter(online))
        return online[mode], mode
    return condition.get("offline", {}), "offline"


def _models_by_condition(conditions):
    models = {}
    for condition in conditions:
        key = condition.get("model_label", condition.get("id", "model"))
        if key not in models and condition.get("curves"):
            models[key] = condition["curves"]
    return models


def _policy_label(policy):
    name = policy.get("type", "unknown")
    threshold = policy.get("threshold")
    return name + (f" (threshold={threshold:.9g})" if isinstance(threshold, (float, int)) else "")


def markdown_report(result, figure_paths=(), figure_warning=None):
    protocol = result.get("protocol", {})
    conditions = result.get("conditions", [])
    diagnostic = _diagnostic(protocol)
    kind = str(protocol.get("kind", "GRU"))
    lines = [f"# GRU {kind} 비교 결과", ""]
    if diagnostic:
        lines += ["**진단 결과 — CPU·시험 실행 또는 부분집합 결과입니다. 정식 전체 test GPU 결과로 보고하지 마세요.**", ""]
    lines += ["동일한 관찰 시점에서 분류 모델의 변화와 정지 정책의 변화를 비교합니다. "
              "아래 latency는 온라인으로 실제 측정한 값이며, 캐시에서 계산한 예측 지표와 구분합니다.", ""]
    model_rows = []
    for label, model in result.get("models", {}).items():
        model_rows.append([label, model.get("n_params", "미기록"), model.get("epoch", "미기록"), model.get("checkpoint", "미기록")])
    if model_rows:
        lines += ["## 모델", "", _table(["모델", "파라미터", "선정 epoch", "체크포인트"], model_rows), ""]
    modes = list(dict.fromkeys(mode for condition in conditions for mode in condition.get("online", {})))
    if modes:
        for mode in modes:
            rows = []
            for condition in conditions:
                metric = condition.get("online", {}).get(mode)
                if metric is None:
                    continue
                latency = metric.get("cumulative_latency_ms", {}).get("mean")
                rows.append([condition.get("id", ""), condition.get("name", ""),
                             _pct(metric.get("stopping_accuracy")), _pct(metric.get("mean_earliness")),
                             _number(metric.get("cumulative_flops_mean"), 3, 1e6, " M"),
                             _number(latency, 3, unit=" ms"), _pct(metric.get("harmful_gap")),
                             _pct(metric.get("max_cumulative_conditional_harmful_gap"))])
            lines += [f"## {MODES.get(mode, mode)}", "", _table(
                ["조건", "내용", "Stopping Accuracy ↑", "Mean Earliness ↓", "누적 연산 추정/스케치", "실측 latency/스케치", "Harmful Gap", "최대 누적 조건부 Gap"], rows), ""]
            costs = []
            for condition in conditions:
                metric = condition.get("online", {}).get(mode)
                if metric is not None:
                    costs.append([condition.get("id", ""), _number(metric.get("model_cumulative_flops_mean"), 3, 1e6, " M"),
                                  _number(metric.get("policy_arithmetic_ops_mean"), 2),
                                  _number(metric.get("cumulative_latency_ms", {}).get("median"), 3, unit=" ms"),
                                  _number(metric.get("cumulative_latency_ms", {}).get("p95"), 3, unit=" ms")])
            lines += [_table(["조건", "모델 행렬 MAC만", "정지 정책 scalar 연산", "latency 중앙값", "latency p95"], costs), ""]
    else:
        lines += ["## 캐시 기반 예측 지표", "", "**실측 온라인 latency가 없습니다. 아래 결과를 latency 측정으로 해석하지 마세요.**", "",
                  _table(["조건", "내용", "Stopping Accuracy", "Mean Earliness", "Harmful Gap"], [
                      [c.get("id", ""), c.get("name", ""), _pct(c.get("offline", {}).get("stopping_accuracy")),
                       _pct(c.get("offline", {}).get("mean_earliness")), _pct(c.get("offline", {}).get("harmful_gap"))] for c in conditions]), ""]
    if conditions:
        reference, reference_mode = _primary(conditions[0])
        differences = []
        for condition in conditions[1:]:
            current, current_mode = _primary(condition)
            acc, early = current.get("stopping_accuracy"), current.get("mean_earliness")
            old_acc, old_early = reference.get("stopping_accuracy"), reference.get("mean_earliness")
            differences.append([condition.get("id", ""), current_mode,
                                f"{100 * (acc - old_acc):+.3f}%p" if acc is not None and old_acc is not None else "미측정",
                                f"{100 * (early - old_early):+.3f}%p" if early is not None and old_early is not None else "미측정"])
        if differences:
            lines += ["## 기준 조건 대비 변화", "", f"기준: {conditions[0].get('name', '')}; {reference_mode}. 관찰 비율의 음수 변화가 더 이른 정지를 뜻합니다.", "",
                      _table(["조건", "집계 방식", "정지 정확도 변화", "관찰 비율 변화"], differences), ""]
    models = _models_by_condition(conditions)
    if models:
        lines += ["## 관찰률별 분류·확신도", "", "정지 정책과 무관하게 모든 평가 스케치를 모든 관찰 시점에서 평가한 값입니다. ECEC는 분류 모델을 바꾸지 않으므로 동일 모델의 분류 정확도 곡선은 같습니다.", ""]
        for label, curves in models.items():
            fractions = curves.get("fractions", protocol.get("fractions", []))
            names = ["관찰률", "정확도", "평균 최대 softmax", "ECE15"]
            count = len(curves.get("accuracy_by_fraction", []))
            rows = [[_pct(fractions[k], 0) if k < len(fractions) else str(k),
                     _pct(curves.get("accuracy_by_fraction", [None] * count)[k]),
                     _pct(curves.get("mean_confidence_by_fraction", [None] * count)[k]),
                     _pct(curves.get("ece15_by_fraction", [None] * count)[k])] for k in range(count)]
            lines += [f"### {label}", "", _table(names, rows), "",
                      f"- 완성 스케치 정확도: {_pct(curves.get('final_accuracy'))}",
                      f"- 과거 최대 정답 margin 대비 감소 비율: {_pct(curves.get('margin_monotonic_violation_rate'))}",
                      f"- 새 관찰 사이 예측 클래스 변경 비율: {_pct(curves.get('prediction_change_rate'))}", ""]
    lines += ["## 정지 정책과 선택", ""]
    for condition in conditions:
        lines.append(f"- {condition.get('id', '')} {condition.get('name', '')}: {_policy_label(condition.get('policy', {}))}")
        agreement = condition.get("mode_decision_agreement", condition.get("agreement"))
        if agreement:
            lines.append(f"  - 모드별 결정 일치: {json.dumps(_plain(agreement), ensure_ascii=False)}")
        if condition.get("offline_online_agreement"):
            lines.append(f"  - 캐시·실측 결정 일치: {json.dumps(_plain(condition['offline_online_agreement']), ensure_ascii=False)}")
    selection = result.get("selection", {})
    if selection:
        lines += ["", "선택 기록은 comparison.json의 selection에 보존합니다. 모델은 validation으로 선정하고, λ와 정지 기준은 test를 보기 전에 고정합니다. λ 탐색을 수행했다면 그 선택에도 validation만 사용합니다."]
    lines += ["", "## 측정·해석 범위", "",
              "- 평가 batch size 1, FP32. 관찰률 10~100%는 전체 stroke point 수 기준이며 Mean Earliness는 명목 관찰 비율의 평균입니다.",
              "- 같은 ceil(N×f) prefix가 반복되면 모델 예측과 ECEC 증거를 재사용합니다. 스케치마다 hidden state와 ECEC 누적 상태를 초기화합니다.",
              "- 모델 연산량은 1 MAC=1 FLOP인 행렬곱 추정치입니다. 정지 정책 scalar 연산은 별도 열로 제시하고 합산 추정치에도 포함합니다. Bias·LayerNorm·모델 비선형 함수 등 기존 제외 항목은 여전히 제외하며 하드웨어 명령 수가 아닙니다.",
              "- 실측 latency는 모델 호출·forward·softmax/max·CPU 읽기와 정지 판단을 포함합니다. 데이터 준비·초기 상태 할당·warmup·FLOPs 집계는 제외합니다.",
              "- Harmful Gap은 ‘완성 스케치에서는 정답이지만 조기 정지 시 오답’인 표본 비율입니다. 정확도 차이 자체와 다릅니다. 누적 조건부 Gap은 해당 시점까지 정지한 집단에서 계산하며 비어 있는 집단은 제외합니다.",
              "- ECEC의 융합 점수를 보장된 정답 확률로 해석하지 않습니다. 위 Gap은 관측 진단값이며 AGC의 위험 통제 보장을 주장하지 않습니다.",
              "- 기본 validation 역할 분할은 클래스별 40% 적합·40% 임계값 선택·20% audit입니다(공식 valid 50,000개이면 20,000/20,000/10,000개). 실제 설정·분할 정보는 protocol/selection을 확인하세요.",
              "- 기존 baseline 체크포인트 선정에 공식 validation이 이미 사용되었으므로 위 분할을 모델 선택으로부터 독립적인 새로운 검증셋으로 주장하지 않습니다.",
              "- 같은 seed의 단일 실행 결과이며, 임계값·λ를 test에서 사후 선택하지 않습니다. tradeoff 그림의 threshold 후보는 validation에서 미리 고정한 값입니다.", ""]
    if protocol:
        lines += ["## 실행 조건", "", "```json", json.dumps(_plain(protocol), ensure_ascii=False, indent=2, allow_nan=False), "```", ""]
    if figure_paths:
        lines += ["## 그림", ""]
        for name in figure_paths:
            lines += [f"![{Path(name).stem}]({name})", ""]
    if figure_warning:
        lines += [f"그림 생성 상태: {figure_warning}", ""]
    return "\n".join(lines)


def kakao_summary(result):
    protocol = result.get("protocol", {})
    conditions = result.get("conditions", [])
    lines = ["GRU 기반 조기 스케치 분류 비교 결과 공유드립니다."]
    if _diagnostic(protocol):
        lines.append("[진단 전용: CPU/시험 실행/부분집합 결과로 정식 전체 test 결과가 아닙니다.]")
    for condition in conditions:
        metric, mode = _primary(condition)
        lines += ["", f"{condition.get('id', '')}. {condition.get('name', '')}",
                  f"- Stopping Accuracy: {_pct(metric.get('stopping_accuracy'))}",
                  f"- Mean Earliness(관찰 비율): {_pct(metric.get('mean_earliness'))}",
                  f"- Harmful Gap: {_pct(metric.get('harmful_gap'))}"]
        for item_mode, item in condition.get("online", {}).items():
            lines.append(f"- {item_mode}: {_number(item.get('cumulative_flops_mean'), 3, 1e6, ' M')}, "
                         f"{_number(item.get('cumulative_latency_ms', {}).get('mean'), 3, unit=' ms')}/스케치")
        if not condition.get("online"):
            lines.append("- 온라인 FLOPs/latency 미측정")
        curves = condition.get("curves", {})
        if curves.get("final_accuracy") is not None:
            lines.append(f"- 완성 스케치 정확도: {_pct(curves['final_accuracy'])}")
    if len(conditions) > 1:
        reference, _ = _primary(conditions[0])
        lines += ["", "기준 조건 대비 변화"]
        for condition in conditions[1:]:
            metric, _ = _primary(condition)
            if all(v is not None for v in (metric.get("stopping_accuracy"), reference.get("stopping_accuracy"),
                                           metric.get("mean_earliness"), reference.get("mean_earliness"))):
                lines.append(f"- {condition.get('id', '')}: 정확도 {100*(metric['stopping_accuracy']-reference['stopping_accuracy']):+.2f}%p, "
                             f"관찰 비율 {100*(metric['mean_earliness']-reference['mean_earliness']):+.2f}%p")
    lines += ["", "※ 표에 있는 각 모드의 latency는 온라인 실측값입니다. 연산량은 모델 행렬 MAC+정지 정책 scalar 연산의 추정치입니다." if any(c.get("online") for c in conditions)
              else "※ 캐시 기반 예측 분석이며 실제 온라인 latency를 측정하지 않았습니다.",
              "※ λ와 정지 기준은 test 전에 고정했으며, 탐색을 수행한 경우 validation만 사용했습니다. ECEC 점수와 관측 Harmful Gap에 통계적 위험 보장을 부여하지 않습니다."]
    return "\n".join(lines) + "\n"


def _plot_figures(output, result):
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        return [], "matplotlib이 없어 그림을 생성하지 않았습니다. 수치 보고서는 정상 저장했습니다."
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    conditions = result.get("conditions", [])
    models = _models_by_condition(conditions)
    diagnostic = " [DIAGNOSTIC]" if _diagnostic(result.get("protocol", {})) else ""
    files = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory / name, dpi=180, bbox_inches="tight")
        plt.close(fig)
        files.append(f"figures/{name}")

    if models:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for label, curves in models.items():
            f = np.array(curves.get("fractions", result.get("protocol", {}).get("fractions", [])), dtype=float)
            a = np.array(curves.get("accuracy_by_fraction", []), dtype=float)
            if len(f) == len(a) and len(f):
                ax.plot(100*f, 100*a, marker="o", label=str(label))
        ax.set(xlabel="Observed points (%)", ylabel="Classification accuracy (%)", title="Accuracy at every observation" + diagnostic)
        ax.grid(alpha=.25)
        ax.legend()
        save(fig, "accuracy_by_observation.png")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for label, curves in models.items():
            f = np.array(curves.get("fractions", result.get("protocol", {}).get("fractions", [])), dtype=float)
            for key, ax, style in [("accuracy_by_fraction", axes[0], "-"), ("mean_confidence_by_fraction", axes[0], "--"), ("ece15_by_fraction", axes[1], "-")]:
                value = np.array(curves.get(key, []), dtype=float)
                if len(f) == len(value) and len(f):
                    ax.plot(100*f, 100*value, style, marker="o", label=f"{label}: {'confidence' if key.startswith('mean_conf') else 'accuracy' if key.startswith('accuracy') else 'ECE15'}")
        axes[0].set(xlabel="Observed points (%)", ylabel="Accuracy / confidence (%)", title="Softmax calibration" + diagnostic)
        axes[1].set(xlabel="Observed points (%)", ylabel="ECE15 (%)", title="Top-label calibration error")
        for ax in axes:
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        save(fig, "confidence_and_ece15.png")
    if conditions:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        width = .75 / max(1, len(conditions))
        has_distribution = False
        for j, condition in enumerate(conditions):
            metric, _ = _primary(condition)
            distribution = metric.get("stop_distribution", [])
            if not distribution:
                continue
            has_distribution = True
            fractions = np.array([s["fraction"] for s in distribution], dtype=float)
            shares = np.array([s.get("share", np.nan) for s in distribution], dtype=float)
            risks = np.array([s.get("cumulative_conditional_harmful_gap", np.nan) for s in distribution], dtype=float)
            label = str(condition.get("id", j))
            axes[0].bar(np.arange(len(fractions)) + (j-(len(conditions)-1)/2)*width, 100*shares, width, label=label)
            axes[1].plot(100*fractions, 100*risks, marker="o", label=label)
            axes[0].set_xticks(np.arange(len(fractions)), [f"{100*f:.0f}" for f in fractions])
        if has_distribution:
            axes[0].set(xlabel="Stop observation (%)", ylabel="Share of sketches (%)", title="Stopping distribution" + diagnostic)
            axes[1].set(xlabel="Stopped by observation (%)", ylabel="Conditional harmful gap (%)", title="Observed cumulative risk (no guarantee)")
            for ax in axes:
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
            save(fig, "stopping_and_harmful_gap.png")
        else:
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for j, condition in enumerate(conditions):
            label = str(condition.get("id", j))
            metric, _ = _primary(condition)
            color = f"C{j % 10}"
            curve = condition.get("tradeoff", [])
            if curve:
                good = [p for p in curve if p.get("stopping_accuracy") is not None and p.get("mean_earliness") is not None]
                ax.plot([100*p["mean_earliness"] for p in good], [100*p["stopping_accuracy"] for p in good], color=color, alpha=.6, label=f"{label} frozen thresholds")
            if metric.get("stopping_accuracy") is not None and metric.get("mean_earliness") is not None:
                ax.scatter(100*metric["mean_earliness"], 100*metric["stopping_accuracy"], color=color, s=70, marker="*", label=f"{label} reported policy")
        ax.set(xlabel="Mean observed fraction (%) - lower is earlier", ylabel="Stopping accuracy (%)", title="Accuracy-earliness tradeoff" + diagnostic)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        save(fig, "accuracy_earliness.png")
    return files, None


def write_report(output_dir, result):
    """Save comparison JSON/Markdown/Kakao text and optional PNG figures.

    Returns a dictionary of absolute saved paths. Input metrics are not mutated.
    Nonfinite diagnostic scalars serialize as null rather than invalid JSON NaN.
    """
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = _plain(result)
    try:
        figures, warning = _plot_figures(output, result)
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        figures = []
        warning = f"그림 생성 실패({type(exc).__name__}): {exc}. 수치 보고서는 정상 저장했습니다."
    rendered = {**result, "artifacts": {"figures": figures, "figure_warning": warning, "plots_skipped": warning}}
    _atomic_text(output / "comparison.json", json.dumps(rendered, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(output / "comparison.md", markdown_report(rendered, figures, warning))
    _atomic_text(output / "kakao_summary.txt", kakao_summary(rendered))
    return {"json": str(output / "comparison.json"), "markdown": str(output / "comparison.md"),
            "kakao": str(output / "kakao_summary.txt"), "figures": [str(output / f) for f in figures]}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Regenerate reports/figures from already measured comparison JSON; no GPU needed")
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    source = Path(args.result).expanduser()
    saved = json.loads(source.read_text(encoding="utf-8"))
    print(json.dumps(write_report(source.parent, saved), ensure_ascii=False, indent=2))
