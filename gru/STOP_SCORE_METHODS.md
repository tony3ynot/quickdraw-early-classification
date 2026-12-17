# GRU B0~B4 후속 비교의 방법과 해석 범위

## 연구 질문과 비교 구조

분류 모델을 고정한 상태에서 정지 점수를 무엇으로 학습하는지와 과거 예측 이력을 사용하는지가 조기 정지 성능에 미치는 영향을 비교합니다. 같은 분류 모델 안에서 조건 B0~B4를 비교하고, 그 경향이 Baseline GRU와 Ranking Loss GRU에서 유지되는지 확인합니다. 두 분류 모델의 가중치는 이 실험에서 갱신하지 않습니다.

| 조건 | 목표 | 정보 | 높은 값이 정지에 유리한 점수 |
|---|---|---|---|
| B0 | 추가 학습 없음 | 현재 확률 | Max Softmax |
| B1 | Correctness | 현재 | q_C |
| B2 | Correctness | 현재와 이력 | q_C |
| B3 | Harmful Risk | 현재 | 1−q_H |
| B4 | Harmful Risk | 현재와 이력 | 1−q_H |

주요 비교는 B0 대 B1, B1 대 B2, B3 대 B4, B1 대 B3, B2 대 B4입니다. B0는 학습 seed가 없는 기준선이며 동일한 값을 세 번 측정했다고 세 독립 학습으로 세지 않습니다.

## 원본 재사용과 GRU 연결

기준은 제공된 최신 `tony3ynot/quickdraw-early-classification` 소스의 `qd/stop_scores.py`, `qd/agc.py`, 관련 설정과 공유 분할입니다. 특징의 순서·정의, MLP 구조와 학습 설정을 원본에 맞춥니다. AGC 소스와 `data_splits/validation_partitions.npz`는 원본 파일을 바이트 동일하게 재사용하고 출처 식별 정보를 보관합니다. 이 패키지의 GRU 연결·예측 캐시·추가 보고 기능을 AGC 알고리즘의 변경으로 설명하지 않습니다.

GRU는 기존 `Linear(3→256) → 단방향 GRU 2층 hidden 256 → LayerNorm → Linear(256→20)`이며 파라미터 수는 796,180개입니다. 기존 Baseline best checkpoint와 λ=6 Ranking Loss best checkpoint를 각각 사용합니다. 기존 ECEC 적용은 정지 정책의 변경이므로 새로운 분류 모델을 뜻하지 않습니다.

## 데이터와 순서 검증

공식 Sketch-RNN QuickDraw npz의 분할을 유지합니다. 클래스 순서는 다음과 같습니다.

```text
cat, dog, rabbit, elephant, fish, car, bus, bicycle, airplane, train,
chair, table, clock, cup, umbrella, tree, flower, mushroom, cloud, mountain
```

클래스당 train 70,000 / valid 2,500 / test 2,500개로, 합계는 1,400,000 / 50,000 / 50,000개입니다. 입력은 시간순 `(Δx, Δy, pen_lift)`이며 기존 train 좌표 표준편차와 정규화 방식을 유지합니다. 최대 길이는 200점입니다. 관찰 점 수는 전체 점 수 N에 대해 `max(1, ceil(N×f))`이고 전체 길이 N을 넘지 않습니다. 부동소수점 오차 처리도 기존 GRU 구현에 맞춥니다.

관찰률은 10%, 20%, …, 100%의 열 시점입니다. 정식 예측은 원래 split의 전체 행 순서를 유지하고 label·length·prefix length·표본 index·체크포인트 식별 정보를 저장합니다. 인과적인 GRU는 전체 시퀀스의 hidden state에서 각 prefix 끝 위치를 읽을 수 있으며, prefix 재추론·hidden state 재사용과의 일치 여부를 진단합니다.

Train 예측은 정지 점수 head 학습에만 사용합니다. Validation은 공유된 원인덱스 파일의 역할을 그대로 적용합니다.

| 역할 | 표본 수 | 사용 목적 |
|---|---:|---|
| model_selection | 10,000 | 정지 점수 head의 checkpoint 선택 |
| screening | 20,000 | AGC 시점별 threshold 후보 탐색 |
| calibration | 20,000 | 고정된 후보에 대한 AGC 최종 검정 |
| test | 50,000 | 최종 관측 성능 평가 |

공유 파일은 seed 20261123으로 생성한 **비층화 분할**이며, 이 패키지에서 새 층화 분할로 대체하지 않습니다. 세 validation 역할은 서로 겹치지 않고 합집합이 원래 valid 50,000개여야 합니다. 기존 GRU ECEC의 20k/20k/10k fit/tune/audit 분할은 용도와 순서가 다르므로 사용하지 않습니다.

공유 파일의 SHA-256은 다음과 같습니다.

```text
2d9d4622878f7a05317cdb8a36df64a57aa1cbe97cb9df9f2c7a102db5e7e271
```

## 학습 target과 미래 정보의 구분

현재 시점 t의 예측을 `pred_t`, 완성 시점의 예측을 `pred_full`, 정답을 y라고 할 때 target은 다음과 같습니다.

```text
Correctness: z_C[t] = 1(pred_t == y)
Harmful Risk: z_H[t] = 1(pred_full == y AND pred_t != y)
```

현재와 완성 예측이 모두 틀리면 Correctness는 0, Harmful Risk도 0입니다. 따라서 낮은 Harmful Risk가 높은 실제 정지 정확도와 같은 뜻은 아닙니다. Mean Earliness와 함께 Stopping Accuracy를 반드시 비교합니다.

완성 예측과 정답은 target 계산 및 평가에만 사용합니다. 입력 특징은 시점 t까지의 확률만 참조합니다. 미래 시점의 logits를 바꾸어도 이전 시점의 특징이 바뀌지 않는지 검사합니다. 이 target 계산에 완성 예측이 들어간다는 사실과 추론 입력에 미래 정보가 섞인다는 것은 구분해야 합니다.

## 현재 특징 52개와 이력 특징 11개

20개 클래스, 열 관찰 시점에서 현재 특징의 순서는 다음과 같습니다.

1. 내림차순 정렬 클래스 확률 20개
2. 원래 클래스 순서의 확률 20개
3. 1위와 2위 확률의 차이인 margin 1개
4. `log(20)`으로 나눈 정규화 entropy 1개
5. 명목 관찰 시점의 one-hot 10개

합계는 52차원입니다. B2와 B4에는 다음 이력 특징 11개를 같은 순서로 추가하여 63차원을 만듭니다.

1. 직전 confidence
2. 현재 confidence에서 직전 confidence를 뺀 값
3. 직전 margin
4. 현재 margin에서 직전 margin을 뺀 값
5. 직전과 예측 클래스가 달라졌는지
6. 현재까지 예측 클래스 변경 횟수를 전체 시점 수 10으로 나눈 값
7. 같은 예측을 연속 유지한 streak 값을 10으로 나눈 값
8. 현재 예측한 클래스에 직전 시점이 부여한 확률
9. 현재·직전 확률 분포의 total variation 거리
10. 현재까지 최대 confidence
11. 현재까지 평균 confidence

첫 관찰 이전의 확률은 균등 분포 `1/20`으로, 첫 시점의 클래스 변경과 streak 값은 0으로 둡니다. 이력 streak는 첫 관찰부터 단순히 1을 부여하는 구현이 아니라 원본의 `(previous_streak + 1) × (1 − changed)` 규칙을 따릅니다.

같은 관찰 점 수가 반복되어 GRU forward를 재사용하더라도 one-hot과 시점별 AGC threshold가 달라질 수 있습니다. 따라서 중복 prefix를 이유로 명목 관찰 시점 자체를 삭제하지 않습니다.

## 정지 점수 MLP 학습

Head는 `52 또는 63 → 128 → 128 → 1`의 Linear 층과 두 ReLU로 구성합니다. 출력 logit에 BCEWithLogits를 적용하고, 추론 점수에는 sigmoid를 사용합니다. B3·B4는 AGC의 큰 값이 정지에 유리하다는 방향에 맞춰 sigmoid 위험 점수를 1에서 뺍니다.

| 항목 | 설정 |
|---|---|
| Seed | 0, 1, 2 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Schedule | CosineAnnealing |
| Batch | 스케치와 시점의 쌍 16,384개 |
| 학습량 | 3 epoch 상당 |
| 선택 평가 주기 | 200 update 및 마지막 update |
| Checkpoint 선택 | model_selection 집합 BCE가 가장 낮은 상태 |

원본은 매 epoch 모든 쌍을 한 번씩 순회하는 방식이 아니라, 전체 `(스케치, 시점)` 쌍에서 `torch.randint`로 복원 추출합니다. 정식 140만 스케치와 열 시점이면 총 update 수는 `int(3 × 14,000,000 / 16,384) = 2,563`입니다. 이 구분을 유지하며 test나 calibration 성능으로 head를 고르지 않습니다.

현재 특징 head의 파라미터는 23,425개이고 이력 포함 head는 24,833개입니다. 두 GRU의 원래 파라미터 수는 그대로이며 B0는 추가 head가 없습니다.

## AGC 보정

팀의 같은 `qd/agc.py`를 사용하고 α=0.03, δ=0.01, grid=0.001로 맞춥니다. Screening에서 후보 threshold를 찾고, 별도의 calibration 표본에서 뒤 시점부터 검정합니다. 높은 정지 점수가 해당 시점의 threshold 이상인 첫 시점에서 확정하며, 마지막 시점에는 최종 예측합니다. 직렬화된 `None`은 그 시점에서의 정지를 금지하는 threshold입니다.

δ=0.01은 다섯 조건에 0.05를 배분한 설정입니다. 이를 여러 backbone과 세 seed 전부를 아우르는 동시 보장이라고 확대해 주장하지 않습니다. 학습 점수 자체가 위험 보장을 제공하는 것도 아닙니다. 모든 시점의 인증 여부와 후보·최종 threshold를 보존합니다.

기존 best backbone 선정에 validation 전체가 이미 사용됐습니다. 따라서 screening과 calibration의 역할 분리는 유지하되, calibration이 backbone 선택으로부터도 완전히 독립적인 새 데이터라는 뜻으로 설명하지 않습니다. Test도 이전 분석에 사용됐으므로 결과는 기존 프로젝트의 탐색적 확장으로 해석합니다.

## 평가와 결과 집계

- Stopping Accuracy: 정지 시점 예측이 정답인 비율
- Mean Earliness: 정지한 명목 관찰률의 평균이며 낮을수록 빠른 정지
- Harmful Gap: 완성 시 정답이지만 정지 시 오답인 표본의 전체 test 비율
- 최대 누적 조건부 Harmful Gap: 각 시점까지 이미 정지한 집단에서의 Harmful Gap 중 최대값
- AUROC: 10~90% 시점에서 현재 정답 여부와 harmful하지 않음을 각각 구분하는 능력
- Paired bootstrap: 같은 test 스케치를 복원 추출한 조건 간 정확도·관찰률 차이

Bootstrap 설정은 원본의 2,000회, seed 20261123을 따릅니다. 이 구간은 고정한 학습·정책에 대한 test 표본 변동을 반영하며 seed 간 학습 불확실성 전체를 대신하지 않습니다. Seed 세 개의 개별 결과와 평균·표준편차, AGC 인증 상태를 함께 남깁니다. 인증 실패 seed를 제거한 평균을 추가로 제시한다면 제외 기준과 포함 개수를 명시하고 전체 결과와 구분합니다.

Harmful Gap은 `full_accuracy − stopping_accuracy`와 같지 않습니다. 최대 누적 조건부 Gap은 조건마다 정지 집단이 달라질 수 있으므로 작은 값만으로 정지 정확도나 전반적인 안전성이 더 좋아졌다고 결론 내리지 않습니다.

## 선택 사항 온라인 비용 측정

기본 연구 실행은 저장된 예측을 이용하는 score 학습·AGC·통계 비교입니다. 정지 기록에서 GRU와 score head의 행렬 FLOPs 추정치를 계산하고, 실제 latency는 별도 온라인 실행에서 측정합니다. 추출 캐시 생성 시간이나 head를 한꺼번에 실행한 시간을 online latency로 보고하지 않습니다.

온라인 측정은 test batch 1, FP32에서 GRU forward, 특징 생성과 이력 갱신, score head, 결과 읽기와 AGC 정지 판단을 포함합니다. Prefix 재추론과 hidden state 재사용을 구분하고 동일 정책의 정지 시점·클래스 일치를 확인합니다. 중복 prefix에서는 GRU 계산을 아낄 수 있지만 각 명목 시점의 head·AGC 판단은 유지합니다.

팀 비교 관례는 행렬 MAC 1회=1 FLOP입니다. GRU 행렬 비용은 `787,200 × 처리한 점 수 + 5,120 × 분류 readout 수`입니다. Score head의 추가 행렬 MAC은 52차원 입력에서 호출당 23,168회, 63차원 입력에서 24,576회입니다. 특징 생성·비선형 함수·정지 판단 등 원소별 산술을 행렬 MAC과 혼합해 실제 하드웨어 명령 수라고 부르지 않습니다. Latency에는 이 과정의 실행 시간을 포함해야 합니다.

기본 온라인 측정 seed는 0이며 다른 seed의 비용은 따로 실행합니다. 결과표에서 측정한 seed와 실행 모드를 명시하고, 측정하지 않은 seed의 latency를 같은 값으로 채우지 않습니다.
