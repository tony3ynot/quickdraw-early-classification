# GRU–ECEC / Margin Ranking 실험 방법

두 패키지는 학습을 마친 2-layer GRU baseline을 기준으로 정지 정책 변화(ECEC)와 학습 목적 변화(Ranking Loss)를 분리해 비교합니다. 새 알고리즘의 성능 향상이나 GPU 실행 성공을 미리 가정하지 않습니다.

## 공통 데이터·모델·평가

- 데이터: 공식 Sketch-RNN QuickDraw `.npz`의 기존 train/valid/test를 유지합니다. 별도 재분할은 validation 내부의 정책 적합 역할 분할뿐입니다.
- 클래스 순서: cat, dog, rabbit, elephant, fish, car, bus, bicycle, airplane, train, chair, table, clock, cup, umbrella, tree, flower, mushroom, cloud, mountain.
- 클래스당 train 70,000 / valid 2,500 / test 2,500, 전체 1,400,000 / 50,000 / 50,000개입니다.
- 입력: 시간순 `(Δx, Δy, pen_lift)`; train의 모든 유효 좌표를 합쳐 구한 단일 표준편차 약 50.841847462497554로 Δx·Δy만 나눕니다. 평균 차감·스케치별 미래 bounding box 정규화는 없습니다.
- 최대 길이는 200점, 오른쪽 zero-padding이며 유효 점만 loss에 포함합니다. 클래스·정규화·길이·체크포인트·예측 캐시의 일치 여부를 검사합니다.
- 모델: Linear(3→256) → 단방향 GRU 2층(hidden 256, dropout 0) → LayerNorm → Linear(256→20), 파라미터 796,180개입니다.
- 관찰 시점은 전체 stroke 수가 아닌 전체 **점 수** N에 대한 10~100%의 열 시점입니다. 관찰 점 수는 `max(1, ceil(N×f))`이며 부동소수점 반올림 오차만 방지합니다.
- 같은 관찰 점 수가 반복되면 예측과 상태를 재사용합니다. ECEC에도 같은 증거를 두 번 넣지 않습니다.
- 정식 test는 전체 50,000개를 FP32·batch 1·TF32 False로 평가합니다. `recompute`는 매번 zero hidden에서 전체 prefix를, `stream_chunk`는 hidden을 유지하며 새 점 묶음을 처리합니다. 스케치마다 상태를 초기화합니다.
- 정책·λ 후보의 선택을 끝내고 저장한 뒤 test를 읽습니다. 설정·경계 정책·선택 결과는 JSON에 남깁니다.

## ECEC

원논문: Junwei Lv, Xuegang Hu, Lei Li, Peipei Li, *An Effective Confidence-Based Early Classification of Time Series*, IEEE Access 7, 96113–96124, 2019. DOI: [10.1109/ACCESS.2019.2929644](https://doi.org/10.1109/ACCESS.2019.2929644).

원문 전문: [저자 논문 본문](https://www.researchgate.net/publication/334532344_An_Effective_Confidence-Based_Early_Classification_of_Time_Series). 구현은 §IV–V, Eq. (3), (7), (8)을 기준으로 합니다. 공식 저자 저장소 링크는 [junweilvhfut/ECEC](https://github.com/junweilvhfut/ECEC)이며, 이 패키지는 기존 GRU에 맞춘 별도 구현입니다.

### 조건부 혼동 통계

시점 k에서 예측한 클래스 a에 대해 다음을 추정합니다.

`r[k,a,y] = count(true=y and pred_k=a) / count(pred_k=a)`

배열 축은 `[관찰 시점, 예측 클래스, 실제 클래스]`입니다. 대각선 precision뿐 아니라 예측이 바뀌는 경우에 필요한 off-diagonal 값도 사용합니다. 기본 smoothing은 0입니다. 적합 표본에서 전혀 예측되지 않은 클래스 행은 해당 적합 집합의 클래스 prior로 대체합니다. 이 fallback과 선택 가능한 additive smoothing은 구현상 명시한 처리입니다.

### 동적 융합

새 스케치에서 모든 클래스 c에 대해 `survival[c]=1`로 시작합니다. 새 점을 실제로 관찰한 시점 k의 예측이 a_k라면:

```text
survival[c] *= 1 - r[k,a_k,c]  (모든 c)
score_k = 1 - survival[a_k]
```

즉, 현재 예측 a_t의 점수는 `1 − product_{k≤t}(1 − r[k,a_k,a_t])`입니다. 이전 예측이 현재 클래스와 달라도 혼동 통계를 통해 기여합니다. 클래스가 바뀌었다고 과거 이력을 버리지 않습니다. 중복 prefix는 갱신하지 않고 직전 점수를 재사용합니다. 분류 모델은 FP32이고 통계·누적 융합은 float64입니다.

### Validation 선택

공식 validation을 seed 0으로 클래스별 40%/40%/20%로 나누어 적합 20,000개, tune 20,000개, audit 10,000개로 사용합니다. 적합은 r 표 계산, tune은 정지 임계값 선택, audit은 선택 뒤 확인에만 사용합니다.

기본 선택 비용은 다음과 같습니다.

`J(θ)=0.8×(1−Stopping Accuracy)+0.2×Mean Earliness`

최초 `score≥θ`에서 멈추며 최종 관찰에서는 무조건 멈춥니다. 논문의 인접 confidence 중간값 정책 영역을 정확한 record-high 이벤트 누적 탐색으로 계산합니다. 경계인 즉시 정지와 최종 강제 정지 후보도 추가했습니다. test 분포를 보고 임계값을 바꾸지 않습니다.

비교 대조군인 validation-matched fixed는 같은 tune 집합에서 ECEC의 정지 정확도 이상을 만족하는 고정 softmax 임계값 중 평균 관찰 비율이 가장 작은 것을 고릅니다. 불가능하면 가장 높은 validation 정확도의 후보를 사용하며 목표 미달을 표시합니다. test의 동일 정확도 보장이나 test에서 사후 조정한 비교가 아닙니다.

### 원논문과 이번 적용의 차이

원논문의 시점별 분류기·5-fold 예측 대신, 하나의 고정 GRU와 held-out validation 적합을 사용합니다. 중복 점 수의 관찰은 재사용합니다. 기존 baseline checkpoint 선택에는 validation 전체가 이미 사용되었으므로, 위 역할 분할이 모델 선택으로부터 독립적인 새로운 검증셋을 만드는 것은 아닙니다.

중첩 prefix의 예측은 상관되어 있습니다. 따라서 독립성 가정으로 얻은 융합 점수를 보장된 정답 확률로 해석하지 않습니다. ECEC에 AGC와 같은 위험 통제 보장을 부여하지 않습니다.

## Discriminative-Margin Ranking Loss

원논문: Shugao Ma, Leonid Sigal, Stan Sclaroff, *Learning Activity Progression in LSTMs for Activity Detection and Early Detection*, CVPR 2016, pp. 1942–1950.

- [공식 소개](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Ma_Learning_Activity_Progression_CVPR_2016_paper.html)
- [공식 원문 PDF](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Ma_Learning_Activity_Progression_CVPR_2016_paper.pdf)

Eq. (11), (13), (14)와 §4.3의 gradient 처리를 사용합니다. 원논문은 동영상 LSTM과 행동 구간 전환을 다루지만 이번 GRU에서는 한 스케치의 정답이 전체 점에서 같으므로 구간 전환 항을 사용하지 않습니다.

각 유효 점에서 softmax 확률 p로 정답과 최대 오답의 margin을 구합니다.

```text
m_t = p_t(y) - max_{c≠y} p_t(c)
h_t = stop_gradient(max_{s<t} m_s)
r_t = max(0, h_t - m_t)
Loss = Dense CE + λ × Ranking Loss
```

첫 점은 ranking penalty가 0입니다. 현재 점을 역사적 최대값에 포함하지 않고, 직전 점 하나가 아닌 **모든 이전 점의 최대값**을 사용합니다. 원논문 §4.3에 따라 과거 softmax 출력에 대한 ranking gradient를 계산하지 않으므로 historical target만 detach합니다. GRU hidden state나 일반 BPTT는 detach하지 않습니다.

Dense CE와 Ranking Loss 모두 배치의 유효 점 loss 합을 유효 점 개수 합으로 나눕니다. 이 집계는 기존 GRU Dense CE와 같은 점 단위 가중을 유지하기 위한 적용 규칙입니다. λ=0은 기존 Dense CE 목적 함수와 동일하도록 처리했습니다.

기본 λ=6은 원논문 §5.3의 설정을 참고한 값이며 QuickDraw 최적값은 아닙니다. 선택적인 sweep은 λ=1,3,6을 각각 30 epoch 학습하고 각 후보의 best validation 평균 정확도로 하나를 선택합니다. 선택이 끝나기 전에 test를 실행하지 않습니다. λ는 재개 설정에 포함하므로 같은 실행에서 바꾸어 이어 학습하지 않습니다.

모델 구조·파라미터·seed·데이터·optimizer·30 epoch를 baseline과 맞추고 처음부터 재학습합니다. 모델의 10개 관찰률별 평균 validation 정확도로 best checkpoint를 선택합니다. 기본 추론은 baseline과 같은 softmax 0.90 정지 규칙입니다.

## 지표와 비용

- **Stopping Accuracy**: 정지 시점 예측이 정답인 비율.
- **Mean Earliness**: 정지한 명목 관찰 비율 f의 평균. 실제 `ceil(Nf)/N` 평균은 별도로 기록합니다.
- **Cumulative FLOPs**: 모델 행렬 MAC 추정과 controller 산술 연산을 분리하고, 합계 추정치도 기록합니다. 1 MAC=1 FLOP로 표기합니다. 기본 모델 prefix 비용은 `787200×T+5120`이며 head는 실제 readout마다 한 번 계산합니다. Bias, LayerNorm, sigmoid/tanh, softmax 등 baseline에서 제외한 모델 연산은 계속 제외합니다.
- **Controller 연산**: ECEC의 새 readout마다 C개 뺄셈·C개 곱셈·점수용 뺄셈 1개, 즉 `2C+1`개를 추가합니다. 비교·인덱싱·Python 명령은 이 산술 추정에서 제외하지만 실제 latency에는 반영됩니다.
- **Cumulative Latency**: 실제 batch 1 모델 호출·forward·softmax/max·확률/클래스의 CPU 읽기·융합·정지 판단까지 측정합니다. CUDA 동기화 뒤 `perf_counter`를 사용합니다. 데이터 준비·초기 hidden/융합 상태 할당·warmup·FLOPs 집계는 제외합니다. 캐시 예측 수집 시간을 온라인 latency로 대신하지 않습니다.
- **ECE15**: 관찰률별 top-label confidence를 15개 동일 폭 bin으로 나눈 기대 보정 오차입니다. ECEC의 융합 점수를 softmax posterior처럼 보정 평가하지 않습니다.
- **Harmful Gap**: 완성 스케치에서는 정답이지만 조기 예측은 오답인 표본 비율입니다. 완성 정확도와 조기 정확도의 단순 차이와 다릅니다.
- **누적 조건부 Harmful Gap**: 각 시점까지 정지한 표본 집단에서 Harmful Gap을 계산합니다. 집단이 비어 있으면 값은 없습니다. 통계적 보장이 아닌 관측 진단입니다.
- **Margin 감소·예측 변경 비율**: 서로 다른 실제 prefix 관찰 사이의 변화만 계산하며 중복 관찰을 새 증거로 세지 않습니다.

Baseline도 같은 온라인 harness에서 다시 실행합니다. 예전 baseline 결과(정지 정확도 92.27%, 평균 관찰률 51.48%)는 참고 JSON으로 보존하며, 새로운 알고리즘의 결과나 새 latency를 대신하지 않습니다. 임계값 tradeoff 그림은 validation에서 고정한 후보들로 test 결과를 묘사하는 용도이고, test에서 하이퍼파라미터를 선택하는 데 쓰지 않습니다.

## 출처·코드 구성

데이터·캐시 및 공통 유틸은 사용자가 제공한 [tony3ynot/quickdraw-early-classification](https://github.com/tony3ynot/quickdraw-early-classification)의 데이터 규약과 코드를 바탕으로 구성했습니다. 기존 사용자 GRU baseline 코드를 재사용하고, `qd_exp` 모듈에 ECEC·ranking loss·검증·비교 보고서를 추가했습니다.
