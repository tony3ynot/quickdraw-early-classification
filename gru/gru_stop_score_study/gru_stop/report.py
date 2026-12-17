"""Reports for the frozen-GRU B0-B4 stop-score study.

The primary summaries always include every recorded head seed.  A disabled
nominal observation is reported as an AGC policy decision, never silently used
to remove a seed from the main comparison.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


CONDITIONS = ("B1", "B2", "B3", "B4")
METRICS = (
    "stopping_accuracy", "mean_earliness", "harmful_gap",
    "max_accumulated_harmful_gap",
)
DEFAULT_LABELS = {
    "B0": "Max Softmax",
    "B1": "Correctness 현재",
    "B2": "Correctness 현재와 이력",
    "B3": "Harmful Risk 현재",
    "B4": "Harmful Risk 현재와 이력",
}


def _finite(value: Any) -> bool:
    try:
        return value is not None and bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _pct(value: Any, digits: int = 3) -> str:
    return f"{100 * float(value):.{digits}f}%" if _finite(value) else "미측정"


def _pp(value: Any, digits: int = 3) -> str:
    return f"{100 * float(value):+.{digits}f}%p" if _finite(value) else "미측정"


def _number(value: Any, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}" if _finite(value) else "미측정"


def _valid(values) -> list[float]:
    return [float(value) for value in values if _finite(value)]


def _mean(values):
    valid = _valid(values)
    return float(np.mean(valid)) if valid else None


def _rate_mean_std(values) -> str:
    valid = _valid(values)
    if not valid:
        return "미측정"
    return f"{100*np.mean(valid):.3f}% ± {100*np.std(valid, ddof=0):.3f}%p"


def _auc_mean_std(values) -> str:
    valid = _valid(values)
    if not valid:
        return "정의되지 않음"
    return f"{np.mean(valid):.4f} ± {np.std(valid, ddof=0):.4f}"


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows) -> str:
    lines = ["| " + " | ".join(map(_escape, headers)) + " |",
             "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(map(_escape, row)) + " |" for row in rows)
    return "\n".join(lines)


def _runs(result: dict, condition: str) -> list[dict]:
    return list(result.get("conditions", {}).get(condition, {}).get("runs", []))


def _label(result: dict, condition: str) -> str:
    return result.get("labels", {}).get(condition, DEFAULT_LABELS[condition])


def _times(indices, fractions) -> str:
    # Every policy stops at the final observation even when its threshold is None.
    times = sorted({int(i) for i in (indices or []) if 0 <= int(i) < len(fractions)-1})
    return "·".join(f"{100*fractions[i]:.0f}%" for i in times) if times else "없음"


def _certification(run: dict, b0: dict, fractions) -> tuple[str, str, str]:
    certification = run.get("certification", {})
    thresholds = run.get("thresholds", [])
    disabled = certification.get("disabled_observation_indices")
    if disabled is None:
        disabled = [i for i, value in enumerate(thresholds) if value is None]
    baseline_disabled = b0.get("certification", {}).get("disabled_observation_indices")
    if baseline_disabled is None:
        baseline_disabled = [i for i, value in enumerate(b0.get("thresholds", [])) if value is None]
    extra = certification.get("extra_disabled_vs_B0")
    if extra is None:
        extra = sorted(set(disabled)-set(baseline_disabled))
    rejected = certification.get("screened_candidates_rejected")
    if rejected is None:
        candidates = run.get("candidate_thresholds", [])
        rejected = [i for i, (candidate, chosen) in enumerate(zip(candidates, thresholds))
                    if candidate is not None and chosen is None]
    return _times(disabled, fractions), _times(extra, fractions), _times(rejected, fractions)


def _ci(value: dict, key: str) -> str:
    point = value.get(f"{key}_diff")
    interval = value.get(f"{key}_ci95")
    if not (_finite(point) and isinstance(interval, (list, tuple, np.ndarray))
            and len(interval) == 2 and all(_finite(x) for x in interval)):
        return "미측정"
    return f"{_pp(point)} [{_pp(interval[0])}, {_pp(interval[1])}]"


def _paired_seed_differences(result: dict, first: str, second: str, metric: str):
    left = {int(run["seed"]): run for run in _runs(result, first)}
    right = {int(run["seed"]): run for run in _runs(result, second)}
    common = sorted(set(left) & set(right))
    differences = [left[seed]["test"][metric]-right[seed]["test"][metric] for seed in common]
    return common, differences


def markdown_report(result: dict) -> str:
    cfg = result.get("config", {})
    protocol = result.get("protocol", {})
    fractions = list(cfg.get("fractions", [i/10 for i in range(1, 11)]))
    hp, agc = cfg.get("heads", {}), cfg.get("agc", {})
    conditions = result.get("conditions", {})
    b0 = conditions.get("B0", {})
    b0_test = b0.get("test", {})
    expected_seeds = list(hp.get("seeds", []))
    smoke = bool(protocol.get("smoke", protocol.get("smoke_only", False)))
    lines = [f"# {result.get('name', 'GRU')} 정지 점수 학습 목표 비교", ""]
    if smoke:
        lines += ["**소규모 시험 실행입니다. 전체 QuickDraw test의 정식 결과로 보고하지 않습니다.**", ""]
    lines += [
        "분류 모델의 가중치를 고정하고 B0~B4의 정지 점수만 비교하였습니다. "
        "아래 주표는 AGC가 정지를 금지한 시점이 있는 실행도 포함한 모든 기록 seed의 결과입니다.", "",
        "## 실험 조건", "",
        f"- Head 학습 train {result.get('n_train', 0):,}개, head 선택 {result.get('n', {}).get('select', 0):,}개, "
        f"AGC screening {result.get('n', {}).get('screen', 0):,}개, AGC calibration {result.get('n', {}).get('calib', 0):,}개, "
        f"test {result.get('n', {}).get('test', 0):,}개",
        f"- Head는 은닉 {hp.get('hidden', '미기록')}개인 두 층 MLP이며 "
        f"학습 seed 설정은 {expected_seeds}입니다. 분류 모델을 다시 학습하지 않았습니다.",
        f"- AGC 설정은 α={agc.get('alpha', '미기록')}, δ={agc.get('delta', '미기록')}, "
        f"grid={agc.get('grid_step', '미기록')}입니다.",
        "- Mean Earliness는 명목 관찰 비율의 평균으로 작을수록 이른 정지입니다. "
        "정확도와 관찰률의 변화는 %p 단위로 표시합니다.", "",
        "## 전체 seed를 포함한 test 결과", "",
        "B1~B4는 seed별 평균 ± 표준편차입니다. 표준편차는 ddof=0으로 계산하며 "
        "데이터 표본에 대한 신뢰구간과 구분합니다. B0는 학습 seed가 없는 단일 정책입니다.", "",
    ]
    rows = []
    fixed = result.get("fixed_0.9")
    if isinstance(fixed, dict):
        rows.append(["Fixed 0.90", "참고 정책", "—"] + [_pct(fixed.get(key)) for key in METRICS])
    if b0_test:
        rows.append(["B0", _label(result, "B0"), "—"] + [_pct(b0_test.get(key)) for key in METRICS])
    for condition in CONDITIONS:
        runs = _runs(result, condition)
        rows.append([condition, _label(result, condition), f"{len(runs)}/{len(expected_seeds) or '?'}"] + [
            _rate_mean_std([run.get("test", {}).get(key) for run in runs]) for key in METRICS])
    lines += [_table(["조건", "학습 목표와 입력", "기록 seed 수", "Stopping Accuracy", "Mean Earliness", "Harmful Gap", "최대 누적 조건부 Harmful Gap"], rows), ""]
    for condition in CONDITIONS:
        runs = _runs(result, condition)
        found = [int(run["seed"]) for run in runs]
        if expected_seeds and sorted(found) != sorted(expected_seeds):
            lines += [f"**{condition}: 설정된 seed {expected_seeds} 중 기록된 seed는 {found}입니다. "
                      "미완료 실행이 있으면 이 표를 전체 반복 결과로 해석하지 않습니다.**", ""]
    if b0_test:
        delta_rows = []
        for condition in CONDITIONS:
            runs = _runs(result, condition)
            delta_rows.append([condition] + [_pp(_mean([
                run.get("test", {}).get(key)-b0_test[key]
                for run in runs if _finite(run.get("test", {}).get(key)) and key in b0_test
            ])) for key in ("stopping_accuracy", "mean_earliness", "harmful_gap")])
        lines += ["## B0 대비 평균 변화", "", _table([
            "조건", "정지 정확도 변화", "평균 관찰률 변화", "Harmful Gap 변화"], delta_rows), "",
            "평균 관찰률이 줄더라도 정지 정확도와 Harmful Gap을 함께 확인해야 합니다. "
            "아래 수치는 결과를 기술하며 학습 목표의 우열을 미리 가정하지 않습니다.", ""]
    comparison_rows = []
    for first, second, purpose in (("B3", "B1", "현재 입력에서 Harmful Risk − Correctness"),
                                   ("B4", "B2", "이력 입력에서 Harmful Risk − Correctness"),
                                   ("B2", "B1", "Correctness에서 이력 추가"),
                                   ("B4", "B3", "Harmful Risk에서 이력 추가")):
        seeds, accuracy = _paired_seed_differences(result, first, second, "stopping_accuracy")
        _, earliness = _paired_seed_differences(result, first, second, "mean_earliness")
        comparison_rows.append([f"{first} − {second}", purpose, ", ".join(map(str, seeds)) or "없음",
                                _pp(_mean(accuracy)), _pp(_mean(earliness))])
    lines += ["## 학습 목표와 과거 이력의 효과", "",
              "같은 seed끼리 뺀 차이를 평균하였습니다. 관찰률 차이가 음수이면 앞 조건이 더 일찍 멈춥니다. "
              "이 표에는 별도로 계산하지 않은 통계 검정이나 신뢰구간을 부여하지 않습니다.", "",
              _table(["비교", "확인할 효과", "공통 seed", "정지 정확도 차이", "관찰률 차이"], comparison_rows), ""]
    certification_rows = []
    if b0_test:
        disabled, extra, rejected = _certification(b0, b0, fractions)
        certification_rows.append(["B0", "—"] + [_pct(b0_test.get(key)) for key in METRICS] + [disabled, extra, rejected])
    for condition in CONDITIONS:
        for run in _runs(result, condition):
            disabled, extra, rejected = _certification(run, b0, fractions)
            certification_rows.append([condition, run.get("seed", "미기록")] + [
                _pct(run.get("test", {}).get(key)) for key in METRICS] + [disabled, extra, rejected])
    lines += ["## Seed별 결과와 AGC의 시점별 판단", "",
              _table(["조건", "seed", "정지 정확도", "평균 관찰률", "Harmful Gap", "최대 누적 조건부 Gap", "정지 금지 시점", "B0 대비 추가 금지", "screening 후보 중 미채택"], certification_rows), "",
              "정지 금지 시점은 최종 threshold가 없는 10~90% 명목 시점입니다. "
              "100%에서는 항상 예측을 확정합니다. 금지 시점이 있다는 사실을 정책 전체의 인증 실패나 "
              "통계적 보장 부재와 같은 뜻으로 쓰지 않습니다. Screening 후보 중 미채택된 시점과 "
              "B0보다 추가로 금지된 시점을 함께 제시하여 각 seed의 동작 차이를 확인합니다. "
              "이러한 실행도 주표에서 제외하지 않았습니다.", ""]
    auc_rows = []
    if b0_test:
        auc_rows.append(["B0", _number(b0.get("auroc_correctness")), _number(b0.get("auroc_not_harmful"))])
    for condition in CONDITIONS:
        runs = _runs(result, condition)
        auc_rows.append([condition,
                         _auc_mean_std([run.get("auroc_correctness") for run in runs]),
                         _auc_mean_std([run.get("auroc_not_harmful") for run in runs])])
    lines += ["## 정지 점수의 예측 성능", "",
              "Test의 10~90% 관찰 시점에 대해 계산한 AUROC입니다. "
              "점수가 클수록 현재 정답이거나 Harmful Gap을 만들지 않는 방향입니다. "
              "100% 시점은 Harmful Risk target이 항상 0이므로 제외합니다.", "",
              _table(["조건", "현재 정답 여부 AUROC", "Harmful Gap 없음 AUROC"], auc_rows), ""]
    cost_rows = []
    for condition in ("B0", *CONDITIONS):
        runs = [b0] if condition == "B0" else _runs(result, condition)
        estimates = [run["cost_estimate"] for run in runs if "cost_estimate" in run]
        if not estimates:
            continue
        values = []
        for mode in ("recompute", "stream_chunk"):
            average = _mean([cost[mode]["cumulative_flops_mean"] for cost in estimates])
            values.append(_number(average / 1e6 if average is not None else None, 3))
        calls = _mean([cost["score_calls_mean"] for cost in estimates])
        cost_rows.append([condition, *values, _number(calls, 3), str(len(estimates))])
    if cost_rows:
        lines += ["## 정지까지의 행렬 연산량 추정", "",
                  "각 test 스케치의 정지 시점과 실제 관찰 점 수로 계산한 스케치당 평균입니다. "
                  "B1~B4는 기록된 모든 seed의 평균이며 모델 행렬곱과 정지 점수 head 행렬곱을 합산하였습니다. "
                  "팀 관례에 따라 MAC 1회를 1 FLOP로 표기하며 단위 M은 백만 회입니다.", "",
                  _table(["조건", "재추론 누적 FLOPs M", "상태 재사용 누적 FLOPs M", "평균 score head 호출 수", "포함 실행 수"], cost_rows), "",
                  "동일한 점 수가 반복되면 GRU와 분류 readout은 재사용하지만, 학습한 정지 점수는 명목 관찰 시점별로 계산합니다. "
                  "특징 생성의 softmax·정렬·entropy·이력 요약, bias·LayerNorm·비선형 함수와 AGC threshold 비교 등은 "
                  "이 행렬 연산량 추정에 포함하지 않았습니다. 실제 하드웨어 명령 수나 추론 시간 측정값과 구분합니다.", ""]
    bootstrap_rows = []
    for condition in CONDITIONS:
        for run in _runs(result, condition):
            bootstrap = run.get("vs_B0", {})
            bootstrap_rows.append([condition, run.get("seed", "미기록"),
                                   _ci(bootstrap, "accuracy"), _ci(bootstrap, "earliness")])
    lines += ["## 같은 test 표본에 대한 paired bootstrap", "",
              f"각 head seed별로 B0와 같은 test 스케치를 복원 추출하였습니다. 설정된 반복 횟수는 "
              f"{cfg.get('bootstrap', {}).get('repeats', '미기록')}회입니다. "
              "구간은 test 표본 추출의 불확실성을 나타내며 head seed 전체의 불확실성을 포함하는 구간은 아닙니다.", "",
              _table(["조건", "head seed", "정지 정확도 차이와 95% 구간", "관찰률 차이와 95% 구간"], bootstrap_rows), "",
              "## 계산 비용과 해석 범위", "",
              "이 보고서는 저장된 GRU 예측 위에서 학습·보정·평가한 결과입니다. "
              "예측 추출 시간이나 head 학습 시간을 Cumulative Latency로 보고하지 않습니다. "
              "위 연산량 표는 명시한 행렬곱 범위의 수식 추정치입니다. 실제 온라인 추론 시간은 별도의 batch 1 평가에서 "
              "GRU, 특징 생성, 정지 점수 head와 AGC 판단을 포함해 측정해야 합니다. 이 보고서 자체의 온라인 latency는 미측정입니다.", "",
              "전체 Harmful Gap과 최대 누적 조건부 Harmful Gap은 서로 다른 정지 집단의 관측 진단값입니다. "
              "점수 자체나 test에서 관측한 3% 이하의 값만으로 통계적 위험 보장을 주장하지 않습니다. "
              "δ의 다섯 조건 배분을 여러 분류 모델과 세 head seed 전체에 대한 동시 보장으로 확대하지 않습니다.", "",
              "기존 GRU 체크포인트 선택에 validation 전체가 이미 사용되었고 공식 test도 이전 분석에 사용되었습니다. "
              "따라서 이 후속 결과는 해당 QuickDraw 조건의 탐색적 비교로 해석합니다. "
              "현재와 과거 예측만 입력에 사용하며 완성 예측과 정답은 학습 target 및 평가에만 사용합니다.", ""]
    return "\n".join(lines)


def kakao_summary(result: dict) -> str:
    protocol = result.get("protocol", {})
    smoke = bool(protocol.get("smoke", protocol.get("smoke_only", False)))
    b0 = result.get("conditions", {}).get("B0", {})
    b0_test = b0.get("test", {})
    cfg = result.get("config", {})
    fractions = cfg.get("fractions", [i/10 for i in range(1, 11)])
    lines = [f"GRU 정지 점수 비교 결과 ({result.get('name', 'GRU')})"]
    if smoke:
        lines += ["※ 소규모 시험 실행이며 정식 전체 test 결과가 아닙니다."]
    lines += ["", f"Train {result.get('n_train', 0):,} / Test {result.get('n', {}).get('test', 0):,}, "
              f"AGC α={cfg.get('agc', {}).get('alpha', '미기록')}, δ={cfg.get('agc', {}).get('delta', '미기록')}",
              "B1~B4는 정지 금지 시점이 있는 실행도 포함한 전체 seed 평균입니다.", ""]
    if b0_test:
        lines.append(f"B0 Max Softmax: 정확도 {_pct(b0_test.get('stopping_accuracy'))}, "
                     f"관찰률 {_pct(b0_test.get('mean_earliness'))}, HG {_pct(b0_test.get('harmful_gap'))}")
    for condition in CONDITIONS:
        runs = _runs(result, condition)
        accuracy = _mean([run.get("test", {}).get("stopping_accuracy") for run in runs])
        earliness = _mean([run.get("test", {}).get("mean_earliness") for run in runs])
        harmful = _mean([run.get("test", {}).get("harmful_gap") for run in runs])
        delta = (earliness-b0_test["mean_earliness"]) if _finite(earliness) and "mean_earliness" in b0_test else None
        extra_disabled = sum(_certification(run, b0, fractions)[1] != "없음" for run in runs)
        lines += [f"{condition} {_label(result, condition)}: 정확도 {_pct(accuracy)}, 관찰률 {_pct(earliness)}, "
                  f"HG {_pct(harmful)} (B0 대비 관찰률 {_pp(delta)})",
                  f"  기록 seed {len(runs)}개, B0보다 추가 금지 시점이 있는 seed {extra_disabled}개"]
    lines += ["", "관찰률은 낮을수록 이른 정지입니다. 정확도와 HG를 함께 비교합니다.",
              "온라인 latency는 별도 측정 대상이며 위 결과에 추출·학습 시간을 대신 넣지 않았습니다.",
              "기존 validation 및 test를 재사용한 탐색적 결과이며, 관측 HG만으로 위험 보장을 주장하지 않습니다."]
    return "\n".join(lines) + "\n"


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_reports(out, result: dict) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_text(out / "summary.md", markdown_report(result))
    _atomic_text(out / "kakao_summary.txt", kakao_summary(result))
