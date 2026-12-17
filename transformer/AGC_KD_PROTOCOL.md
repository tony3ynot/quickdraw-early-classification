# Transformer + AGC/KD 통제 실험

실험 버전: `transformer4_agc_kd_v1`. 설정 파일: `configs/agc_kd_20cls.yaml`.

## 실험 조건

|조건|학습|정지 정책|
|---|---|---|
|T0|Dense CE Baseline|최대 softmax ≥ 0.9|
|T1|T0와 같은 체크포인트|Conditional AGC|
|T2|Dense CE + full-to-prefix KD|최대 softmax ≥ 0.9|
|T3|T2와 같은 체크포인트|KD 출력으로 별도 보정한 Conditional AGC|

기존 Baseline은 validation 50,000개 전체로 checkpoint 선택. 해당 checkpoint와 같은 validation의 재사용은 AGC의 독립 calibration 조건과 충돌. 이번 2×2 실험은 새 Baseline과 KD 각각 30 epoch 학습. 기존 보고서·체크포인트 보존. 기존 수치와 이번 T0의 구분.

공식 Google 분할 유지: train 1,400,000 / valid 50,000 / test 50,000. Validation 내부만 seed 20261123의 무작위 순열로 모델 선택 10,000 / 후보 탐색 20,000 / 검정·최종 보정 20,000 분리. 세 집합 상호 배타성 및 원본 index 저장. 클래스별 층화 미적용, 실제 클래스 분포 저장. Test는 모든 모델 선택·보정 완료 후 개봉. Test 기반 정책/하이퍼파라미터 선택 제외.

## 모델·전처리·학습

4 causal Transformer layers, d=128, heads=4, FFN=512, pre-LN, GELU, sinusoidal PE, dropout=0.1, 796,436 parameters. Backbone 변경 없음. 입력은 stroke-3 `(dx,dy,pen_lift)`. Upstream Sketch-RNN의 RDP 전처리 사용, 추가 스케치 변환 없음. 모든 train dx/dy의 공통 population std로 나눔, 평균 차감 없음. Pen 값 유지. 실제 길이 이후의 오른쪽 0 padding을 loss에서 제외. max_len=200, truncation 발생 시 중단. 스케치 전체 bbox·미래 길이·진행률을 모델 feature로 입력하지 않음.

Baseline/KD 동일 seed=0, 초기 가중치 SHA256 및 epoch별 shuffle seed 검증. Student는 Baseline 가중치로 초기화하지 않고 무작위 초기화. 30 epoch, batch 512, drop_last=True (epoch당 2,734 steps), AdamW lr=1e-3, weight_decay=.05, warmup 1,000 steps 후 cosine, grad clip=1, BF16 학습. Validation FP32, batch 1. 최적 checkpoint 기준: 모델 선택 집합의 10개 관찰 비율 정확도 단순 평균. 조기 종료 없음.

KD Teacher: 새 Baseline의 best checkpoint 고정, FP32 full-sketch logits. Train의 원본 index 순서로만 캐시 생성. Teacher gradient 차단, teacher checkpoint·target 배열 SHA256 저장.

각 유효 point의 손실:

`L = CE(student_prefix, y) + 0.5 * T^2 * KL(softmax(teacher_full/T) || softmax(student_prefix/T)), T=2`.

CE/KL 모두 유효 point 전체 개수로 평균. Padding gradient 0. 완성 그림의 오분류를 포함한 Teacher soft targets 사용, 별도 confidence gate 없음. KD 온도는 학습에만 적용하며 평가 softmax 온도는 1. CVPR 2019의 full-to-partial 개념을 적용한 logit KD이며, 해당 논문의 progressive feature/MSE/MMD 전체 절차 재현과 구분.

## AGC 정의와 검정

Ringel et al., ICML 2024의 **Accumulated Accuracy Gap Control**, Algorithm 1/2 적용. Gradient clipping의 약어와 구분.

`L_gap = I(full prediction correct AND early prediction wrong)`.

단순한 `full accuracy - stopping accuracy`와 다름. Early가 full 오류를 복구한 사례로 harmful stop을 상쇄하지 않음.

제어 대상은 `E[L_gap | tau <= t]`인 누적 정지 집단. 개별 사례 또는 정확히 t에 정지한 집단의 정확도 보장과 구분. 허용 gap `alpha=.03` (3%p). 각 backbone의 `delta=.025`, 두 AGC 정책 전체 실패확률 합계 ≤ .05. Fixed 0.9는 이 보장 대상에 포함하지 않음.

1. Screening 집합에서 시간 순서대로 threshold grid 0:.001:1 탐색. 누적 empirical harmful gap ≤ alpha인 첫 threshold 선택, 불가능 시 infinity.
2. 독립 calibration 집합에서 threshold를 마지막 시점부터 하나씩 공개. 각 후보에 대해 모든 누적 정지 집단을 binomial CDF p-value로 검정. 하나라도 p>delta 또는 빈 집단이면 고정 순서 검정 중단, 직전 통과 정책 채택. 모든 정책이 실패하면 full-only fallback.

누적 집단 검정은 intersection-union test이며, 시간별 Bonferroni 재분배 불필요. 두 backbone의 동시 검증만 delta/2 적용. Screening의 임계값 최적화만 수행한 결과는 AGC 최종 결과로 사용하지 않음. 빈 집단의 risk는 0으로 간주하지 않음.

이론의 i.i.d. calibration/deployment 및 독립 모델 조건을 명시. 공식 데이터셋 자체의 i.i.d. 모집단 표본성은 검증 대상 외. 고정된 공식 파일의 표본 구성을 이유로 모든 미래 사용자에 대한 보장으로 확대 해석하지 않음.

## 평가·비용 범위

관찰 비율 10,20,...,100%, 관찰 point `ceil(N*f)`; duplicate point count는 추론 재사용, 각 nominal 관찰 시점의 정지 정책은 재판단. Fixed: max softmax ≥ .9 첫 도달 또는 마지막 시점. AGC: 시간별 calibrated threshold 사용 또는 마지막 시점. Mean Earliness는 nominal f_stop 평균.

모든 평가 B=1, FP32, TF32 off, L4, CPU threads 2. 진행률별 logits도 각 prefix 실제 recompute로 산출. 각 정책의 Recompute 및 KV cache 실제 실행 비용 별도 측정, 정책·mode 실행 순서 순환, 100개 전체 sketch warmup 제외.

Latency: 각 실제 실행 구간의 wall-clock 합계. 모델, softmax/top1, 결과 host 동기화, 정지 비교 포함. 사전 GPU 입력 로딩·전처리, 실제 그리는 시간, cache 사전 할당/reset 제외. KV 갱신은 실행 구간 포함. FLOPs는 실제 중복 없는 추론 횟수까지만 합산. 메모리 reset 비용 제외 범위 명시. 기존 보고서 latency와 같은 실행 세션의 값으로 오인하지 않도록 신규 측정 표 사용.

1 MAC=1 FLOP, Linear 및 dense QK/AV와 마지막 위치 head 포함. bias, norm, GELU, softmax, PE, residual add, memory ops 제외. Recompute `F(T) = 1024*T² + 786816*T + 2560`. KV cache는 새 query Q × 전체 key (P+Q) 기준의 직사각 attention 계산. Cache/일반 모드 수치 오차 검증 및 실제 정지 불일치 수 저장. AGC 보정은 recompute 기준이며 cache 수치 차이 발생 시 별도 실제 정확도와 함께 보고.

산출: T0..T3 stopping accuracy/earliness/cumulative FLOPs/latency, Test Acc@10..100, Acc@10..30 평균, 10개 시점 평균, Progressive AUC(10~100% 사다리꼴 적분), normalized AUC=AUC/0.9, NLL/Brier/ECE15, 누적 harmful gap, stop distribution 원시 데이터, paired bootstrap(2,000회) 차이 구간. 단일 seed이며 bootstrap은 학습 seed·GPU 반복 변동을 대표하지 않음.

## 실행·관찰·오류·재개

새 VM: `bash scripts/bootstrap_agc_kd.sh`.

분리 실행: `bash scripts/launch_agc_kd.sh`. SSH 종료 후 계속 실행. 동일 run의 중복 실행은 kernel lock으로 차단.

진행 확인:

```bash
python3 scripts/study_status.py
tail -n 50 -f ~/runs/transformer4_agc_kd_v1/pipeline.log
```

오류 파일: `FAILED.json`(예외·traceback·마지막 단계), `SHELL_FAILED`(테스트/환경 shell 오류). 중단 후 같은 launch 명령으로 재개. 학습 `last.pt`는 500 step마다 atomic 저장, epoch별 optimizer/scheduler/RNG까지 별도 보존. 중단 시 마지막 micro checkpoint 이후 최대 499 step 재실행. Epoch 내 shuffle offset 및 dropout RNG 복원. Teacher cache는 flush 완료 row부터 재개. 완료된 traces/calibration/evaluation은 hash 확인 후 재사용, 중단된 evaluation 단계는 해당 단계 처음부터 재실행. Config/source 변경 후 같은 run으로 재개 금지.

완료 표시: `COMPLETED.json`. 결과: `report.html`, `report.md`, `results.json`, `stopping_results.csv`, `accuracy_by_observation.csv`, `manifest.json`, 모델별 `test_costs/records.npz`. 원본 logits, 분할 index, 설정, 환경 freeze 및 source.zip 보존. 자동 모니터링·자동 하이퍼파라미터 수정 없음.

## 출처

- AGC 논문: https://proceedings.mlr.press/v235/ringel24a.html
- AGC 공식 구현: https://github.com/liranringel/etc (`conditional_calibration.py`, `ltt.py`)
- KD: https://arxiv.org/abs/1503.02531
- Full-to-partial 선행연구: https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_Progressive_Teacher-Student_Learning_for_Early_Action_Prediction_CVPR_2019_paper.html
- 데이터: https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset
