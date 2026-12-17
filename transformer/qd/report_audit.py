"""Audit recorded predictions and collect the experiment's reporting fields."""
import ast
import hashlib
import json

import numpy as np
import torch
import yaml


def audit_and_methods(output, result, raw, history):
    cfg = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    info, train = result["info"], result["info"]["train"]
    metric = result["early_stopping"]["modes"]["recompute"]
    tc, mc = cfg["train"], cfg["model"]
    classes = info["classes"]
    n = len(raw["labels"])
    assert n == info["n_split"] == result["early_stopping"]["n_sketches"] == 50000
    np.testing.assert_array_equal(np.sort(raw["indices"]), np.arange(n))
    np.testing.assert_array_equal(np.bincount(raw["labels"], minlength=20), np.full(20, 2500))
    assert best["epoch"] == info["checkpoint_epoch"]
    assert last["epoch"] == len(history) == tc["epochs"]
    assert cfg["model"] == info["model_config"] == best["config"]["model"]
    assert cfg["data"]["classes"] == best["classes"] == classes
    assert sum(value.numel() for value in best["model"].values()) == info["n_params"]
    stop = raw["recompute_stop_index"]
    observed = (raw["lengths"][:, None] * np.arange(1, 11) + 9) // 10
    executed = np.arange(10)[None, :] <= stop[:, None]
    executed[:, 1:] &= observed[:, 1:] != observed[:, :-1]
    d, layers, ff = (mc[key] for key in ("d_model", "n_layers", "dim_feedforward"))
    costs = 3 * observed * d + layers * (
        4 * observed * d * d + 2 * observed ** 2 * d + 2 * observed * d * ff) + d * 20
    reconstructed = (costs * executed).sum(axis=1)
    np.testing.assert_array_equal(reconstructed, raw["recompute_cumulative_flops"])
    np.testing.assert_array_equal(executed.sum(axis=1), raw["recompute_n_readouts"])
    np.testing.assert_array_equal((observed * executed).sum(axis=1), raw["recompute_points_processed"])
    accuracy = float((raw["labels"] == raw["recompute_pred"]).mean())
    earliness = float(np.asarray(result["fractions"])[stop].mean())
    latency = float(raw["recompute_latency"].mean() * 1000)
    assert np.all((raw["recompute_confidence"] >= .9) | (stop == 9))
    for actual, recorded in ((accuracy, metric["stopping_accuracy"]),
                             (earliness, metric["mean_earliness"]),
                             (latency, metric["cumulative_latency_ms"]["mean"]),
                             (float(reconstructed.mean()), metric["cumulative_flops_mean"])):
        assert abs(actual - recorded) < 1e-10

    text = (output / "data_summary.txt").read_text(encoding="utf-8")
    counts, length_stats = {}, {}
    for line in text.splitlines():
        columns = line.split()
        if columns and columns[0] in classes:
            counts[columns[0]] = dict(zip(("train", "valid", "test"), map(int, columns[1:4])))
            length_stats[columns[0]] = {"min": int(columns[4]), "mean": float(columns[6]), "max": int(columns[8])}
    assert len(counts) == 20
    truncation = ast.literal_eval(next(line.split("잘린 스케치 수:", 1)[1]
                                    for line in text.splitlines() if "잘린 스케치 수:" in line).strip())
    assert not any(truncation.values())
    optimizer = {key: value for key, value in last["optimizer"]["param_groups"][0].items() if key != "params"}
    scale = float(best["scale"])
    n_train = sum(values["train"] for values in counts.values())
    steps, remainder = divmod(n_train, tc["batch_size"])
    audit = {
        "status": "PASS", "test_samples": n, "unique_complete_test_indices": True,
        "metric_recalculation": {"stopping_accuracy": accuracy, "mean_earliness": earliness,
                                 "cumulative_flops_mean": float(reconstructed.mean()),
                                 "cumulative_latency_ms_mean": latency},
        "all_sample_flops_and_readouts_reproduced": True, "normalization_scale": scale,
        "data_counts": counts, "truncated": truncation, "train_lengths": length_stats,
        "optimizer": optimizer, "selected_checkpoint_validation": best["val"],
        "measurement_environment": {key: info[key] for key in (
            "gpu", "torch", "cuda", "python", "cpu_threads", "batch_size", "precision", "allow_tf32")},
        "training_source_commit": info["source_commit"],
        "input_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                         for name in ("best.pt", "last.pt", "eval_test.json", "predictions_test.npz")},
    }
    (output / "report_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    sections = [
        ("데이터", [
            ("출처·버전", "공식 Sketch-RNN QuickDraw .npz; Google 배포 RDP ε=2.0 단순화 결과 사용"),
            ("분할", "배포 파일의 train / valid / test 분할 유지; 별도 재분할 없음"),
            ("클래스당 표본", "Train 70,000 / valid 2,500 / test 2,500"),
            ("전체 표본", "Train 1,400,000 / valid 50,000 / test 50,000"),
            ("클래스·label 순서", ", ".join(classes)),
            ("입력", "시간순 stroke-3 점 시퀀스 [T,3]: (Δx, Δy, pen_lift)"),
        ]),
        ("전처리", [
            ("좌표 정규화", f"Train의 유효 Δx·Δy 전체를 함께 모아 계산한 단일 표준편차 s={scale:.12f}(ddof=0)로 두 좌표 나눗셈"),
            ("정규화 적용", "평균 차감 없음; valid·test에 동일 train 상수 적용; pen_lift 0/1 유지"),
            ("길이 제한", "최대 200점, 초과 시 앞부분 유지; 실제 잘림 train / valid / test 모두 0건"),
            ("실제 길이", f"Train 최대 {max(v['max'] for v in length_stats.values())}점; test 최소 {int(raw['lengths'].min())}점 / 최대 {int(raw['lengths'].max())}점"),
            ("Padding", "오른쪽 zero-padding 및 배치 내 최대 길이 사용; padding 위치의 loss 제외"),
            ("Causal mask", "유효 점에서 미래 점과 뒤쪽 padding의 attention 참조 차단"),
            ("수치 형식", "저장 int16 → 입력 float32; 학습 forward에 BF16 autocast 적용"),
            ("추가 변형", "추가 회전·이동·리샘플링·이미지 변환·스케치별 bounding-box 정규화 없음"),
        ]),
        ("모델", [
            ("구조", "Linear(3→128) → sinusoidal 위치 인코딩 → causal Transformer 4층 → LayerNorm → Linear(128→20)"),
            ("Attention", "d_model 128, heads 4, head dimension 32"),
            ("Feed-forward", "128→512→128, GELU, Pre-LN"),
            ("위치 인코딩·Dropout", "고정 sinusoidal, 최대 200점; Transformer 블록 dropout 0.1, 평가 시 비활성화"),
            ("분류 표현", "관찰한 마지막 유효 점의 hidden state; 평가 readout마다 분류 head 1회"),
            ("파라미터", f"{info['n_params']:,}개"),
        ]),
        ("학습", [
            ("목적 함수", "Uniform Dense CE: 배치의 모든 유효 점 loss 합 / 배치의 유효 점 수 합"),
            ("Loss 가중", "유효 점별 동일 가중치; 긴 스케치의 전체 loss 기여 증가; padding 제외"),
            ("학습 횟수·배치", f"{tc['epochs']} epoch, train batch {tc['batch_size']}; epoch당 {steps:,} update, 전체 {train['steps_done']:,} update"),
            ("배치 구성", f"Epoch별 shuffle, drop_last=True; epoch별 마지막 {remainder}개 표본 제외"),
            ("Optimizer", f"AdamW, initial lr {tc['lr']}, β={tuple(optimizer['betas'])}, ε={optimizer['eps']}, weight decay {tc['weight_decay']}"),
            ("스케줄·안정화", f"{tc['warmup_steps']:,} step 선형 warmup → cosine decay; gradient norm clipping {tc['grad_clip']}; BF16 autocast"),
            ("재현 설정", f"Seed {cfg['seed']}; 단일 seed 학습"),
            ("Validation", "전체 50,000개, batch size 1, FP32; epoch별 10개 진행률 정확도 평균으로 best 선정"),
            ("선정 체크포인트", f"Epoch {best['epoch']}; validation 진행률 평균 {best['val']['mean_acc']:.2%}, 완성 스케치 {best['val']['final_acc']:.2%}"),
            ("순수 학습 시간", f"{train['train_seconds']:,.1f}초 ({train['train_seconds']/3600:.2f}시간); validation 제외"),
            ("Validation 시간", f"{train['val_seconds']:,.1f}초 ({train['val_seconds']/3600:.2f}시간)"),
            ("학습·검증 시간 합", f"{train['train_seconds']+train['val_seconds']:,.1f}초 ({(train['train_seconds']+train['val_seconds'])/3600:.2f}시간); 최종 test 평가 제외"),
            ("최대 GPU 메모리", f"학습 프로세스의 torch 최대 할당량 {train['peak_gpu_memory_gb']:.2f} GiB"),
        ]),
        ("평가·측정", [
            ("평가 환경", f"{info['gpu']}, batch size 1, FP32, TF32 {info['allow_tf32']}, CPU threads {info['cpu_threads']}"),
            ("소프트웨어", f"Python {info['python']}, PyTorch {info['torch']}, CUDA runtime {info['cuda']}"),
            ("관찰 시점", "전체 점 수 N 기준 10%,20%,…,100%; m=max(1,ceil(N×f))점 관찰"),
            ("정지 정책", "최대 softmax 확률 ≥ 0.90인 첫 시점에서 확정; 미도달 시 100%에서 확정"),
            ("재추론", "시점별 prefix 전체 재추론(recompute), KV cache 미사용; 중복 prefix 길이에서 기존 예측 재사용"),
            ("Stopping Accuracy", "정지 시점 예측이 정답인 스케치 수 / 전체 test 스케치 수"),
            ("Mean Earliness", "mean(f_stop), f_stop∈{0.1,0.2,…,1.0}; 명목 평가 비율 기준"),
            ("확률 보정", "Temperature scaling 및 별도 확률 보정 없음; threshold 0.90 고정"),
            ("진행률별 정확도", "조기 정지 없이 모든 test 스케치의 각 관찰 시점 예측으로 산출"),
            ("FLOPs 단위", "Multiply-accumulate 1회=1 FLOP; dense 행렬 곱 기준 수식 추정"),
            ("FLOPs 비교 조건", "1 MAC=2 FLOPs 기준 도구와 집계 단위 및 연산 포함·제외 범위 통일 후 비교"),
            ("단일 prefix 비용", "F(T)=3Td+L(4Td²+2T²d+2Td·d_ff)+dC=1,024T²+786,816T+2,560"),
            ("누적 FLOPs", "정지까지 실제 실행한 서로 다른 prefix의 F(T) 합산 후 test 평균"),
            ("FLOPs 포함", "입력 projection, Q/K/V·출력 projection, QKᵀ·AV, FFN projection, 마지막 점 분류 head"),
            ("FLOPs 제외", "Bias, LayerNorm, GELU, softmax, 위치 인코딩·residual 덧셈 등 원소별 연산"),
            ("Attention 비용", "Causal mask 영역을 포함한 dense 연산 기준; 커널별 실제 하드웨어 명령 수와 별도"),
            ("Latency 시간계", "time.perf_counter; 추론 직전 CUDA synchronize; .item()으로 GPU 결과 완료 동기화"),
            ("Latency 포함", "Python 모델 호출, 모델 forward, softmax·argmax, 최댓값·클래스의 CPU 읽기"),
            ("Latency 제외", "데이터 로딩·정규화·입력 준비 및 사전 GPU 적재, 스케치 작성 대기, FLOPs 집계, 워밍업"),
            ("워밍업", "스케치 100개에 정지 정책 실행; 본 측정 집계 제외"),
            ("집계", "정지까지 스케치별 누적 후 test 50,000개 평균; 스케치별 순차 추론 1회 측정"),
        ]),
        ("보고 항목 재점검", [
            ("데이터·체크포인트", "클래스별 표본 수, 정규화 상수, 잘림 0건, 저장 설정 및 파라미터 수 대조"),
            ("원시 예측", "Test 인덱스 50,000개 중복·누락 없음; 클래스별 2,500개 확인"),
            ("지표 재계산", "원시 예측에서 Stopping Accuracy·Mean Earliness·Latency 평균 재현"),
            ("연산량 재계산", "전체 표본의 관찰 점 수·정지 시점에서 누적 FLOPs·호출 수·처리 점 수 재현"),
            ("구현 검증 기록", "Transformer 검증 19개 통과; causality·prefix 일치·정지 규칙·FLOPs profiler 대조 포함"),
            ("실험 범위", "Uniform Dense CE, 단일 seed; loss weighting·prefix sampling·KD 추가 실험 미포함"),
            ("체크포인트 보존", f"Best epoch {best['epoch']} / last epoch {last['epoch']} / checkpoints 폴더의 개별 재개 파일"),
            ("학습·측정 소스", info["source_commit"]),
        ]),
    ]
    return sections, audit
