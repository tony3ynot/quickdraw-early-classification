# QuickDraw 2-layer GRU baseline

완료한 Mamba 실험과 같은 QuickDraw 원본·전처리 캐시를 사용해 GRU를 학습하고 평가하는 독립 실행 패키지입니다. 기존 `~/venvs/qd` 환경을 사용하고, 결과는 `~/runs/gru2_20cls`에 저장합니다. Mamba 모델 파일이나 결과를 수정하지 않습니다.

문법 검사·FLOPs 단위 검사 4개와 NumPy 기반 데이터 캐시·정규화 검사를 통과했습니다. 정식 GPU 학습 결과는 포함하지 않습니다. 이 패키지를 작성한 환경에는 PyTorch와 GPU가 없어 모델 실행 검증을 완료하지 못했습니다. **아래 VM 시험 실행을 통과한 뒤 정식 학습을 시작하세요.**

## 1. 파일을 VM으로 옮기기

채팅에서 `QuickDraw_GRU_Baseline.zip`을 다운로드합니다. Google Cloud의 VM **SSH 창**에서 파일 업로드 메뉴를 열고 ZIP을 업로드합니다. 아래 설명은 파일이 VM의 홈 디렉터리 `~/QuickDraw_GRU_Baseline.zip`에 저장되었다고 가정합니다.

SSH 창에서 아래 명령을 하나씩 실행합니다.

```bash
python3 -m zipfile -e ~/QuickDraw_GRU_Baseline.zip ~
```

```bash
cd ~/gru_baseline
```

기존 환경과 GPU를 확인합니다. Mamba 학습에 사용한 환경이므로 드라이버나 PyTorch를 다시 설치할 필요가 없습니다.

```bash
source ~/venvs/qd/bin/activate
```

```bash
python -c "import torch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

`CUDA: True`와 GPU 이름이 출력되어야 합니다. 이 명령은 일반 SSH 터미널에서 실행합니다.

## 2. 데이터 경로 확인과 시험 실행

기본 설정은 다음 경로를 사용합니다.

| 내용 | 경로 |
| --- | --- |
| 기존 공식 `.npz` 파일 | `~/data/quickdraw/sketchrnn` |
| 기존 Mamba 전처리 캐시 | `~/data/quickdraw/cache` |
| 새 GRU 정식 실행 결과 | `~/runs/gru2_20cls` |
| GRU 시험 실행 결과 | `~/runs/gru_smoke_<실행별 이름>` |

기존 Mamba 설정의 데이터 경로가 다르다면 `configs/gru_20cls.yaml`의 `data.raw_dir`, `data.cache_dir`를 해당 경로로 바꿉니다. 같은 클래스 순서와 최대 길이로 만든 캐시는 재사용합니다. 캐시가 없으면 공식 `.npz` 파일로 캐시를 생성하며, 원본도 없으면 없는 클래스 파일을 다운로드합니다.

데이터 개수와 정규화 상수를 확인합니다.

```bash
python -m qd_gru.data --config configs/gru_20cls.yaml
```

총 개수가 train **1,400,000**, valid **50,000**, test **50,000**인지 확인합니다. 기본 설정은 공식 클래스별 표본 수와 캐시의 클래스 순서를 검사합니다. 정규화 상수는 기존 캐시의 train에서 계산한 값을 그대로 사용합니다.

단위 검사, 실제 데이터 20 step 시험 학습, test 32개로 세 가지 실행 방식의 시험 평가를 실행합니다.

```bash
bash scripts/smoke.sh
```

이 단계는 GRU의 인과성, 상태 재사용 등 구현 검사와 설치된 GPU 환경의 BF16 학습 가능 여부를 확인하기 위한 것입니다. 시험 실행의 가중치는 실행마다 다른 `gru_smoke_…` 디렉터리에 분리하며, 정식 30 epoch 학습의 재개 지점으로 사용하지 않습니다. 오류가 발생하면 정식 학습을 시작하기 전에 오류 내용을 확인하세요. 시험 평가는 부분집합 진단으로 표시되며 최종 결과로 사용하지 않습니다.

## 3. SSH가 끊겨도 계속되도록 정식 실행하기

새 tmux 세션을 만듭니다.

```bash
tmux new -s gru
```

tmux 안에서 아래 명령을 하나씩 실행합니다.

```bash
cd ~/gru_baseline
```

```bash
bash scripts/run_baseline.sh configs/gru_20cls.yaml
```

스크립트는 30 epoch 학습 후 best 체크포인트로 test 평가를 실행합니다. 같은 실행 이름으로 스크립트를 중복 실행하면 잠금으로 차단합니다.

터미널에서 빠져나올 때는 **Ctrl+B를 누르고 손을 뗀 뒤 D**를 누릅니다. 학습 프로세스는 tmux 안에서 계속 실행됩니다. SSH에 다시 접속하면 아래 명령으로 화면에 돌아옵니다.

```bash
tmux attach -t gru
```

SSH 연결만 끊긴 경우에는 먼저 이 명령으로 기존 세션을 확인하세요. 학습 명령을 새로 실행할 필요가 없습니다.

VM 재부팅 등으로 학습 자체가 종료되었다면 새 tmux 세션에서 같은 `run_baseline.sh` 명령을 실행합니다. `last.pt`에 저장된 **마지막 완료 epoch 다음부터** 재개합니다. 중단된 epoch의 일부 step은 다시 실행합니다. 첫 epoch가 끝나기 전에 중단됐다면 저장된 epoch 0 초기 상태에서 다시 시작합니다.

GRU의 총 소요 시간은 아직 측정하지 않았습니다. 팀에서 언급한 3시간은 예상치이며, GRU에도 그대로 적용되는 측정 결과가 아닙니다. 첫 epoch 로그로 실제 소요 시간을 확인하세요. 검증과 최종 batch 1 평가 시간은 순수 학습 시간 외에 추가됩니다.

## 실험 설정

| 항목 | 설정 |
| --- | --- |
| 입력 | 시간순 stroke-3 `(Δx, Δy, pen_lift)` |
| 분할 | 공식 Sketch-RNN `.npz`의 train / valid / test 유지 |
| 클래스당 개수 | 70,000 / 2,500 / 2,500 |
| 좌표 정규화 | train의 모든 유효 Δx·Δy를 합쳐 구한 단일 표준편차로 나눗셈; 평균 차감 없음 |
| 펜 상태 | 0/1 유지 |
| 길이 | 최대 200점; 초과 시 앞부분 유지; 실제 잘림은 캐시 메타데이터로 확인 |
| Padding | 오른쪽 zero-padding; 유효 점의 loss만 사용 |
| 모델 | Linear(3→256) → 단방향 GRU 2층(hidden 256) → LayerNorm → Linear(256→20) |
| Dropout | 0.0 |
| 파라미터 | 796,180개 |
| 목적 함수 | 모든 유효 점의 CE 합 / 유효 점 개수; 긴 스케치의 전체 기여가 더 큼 |
| 학습 | 30 epoch, batch 512, shuffle, drop_last=True |
| Optimizer | AdamW, lr 0.001, weight decay 0.05 |
| 스케줄 | 1,000 step 선형 warmup → cosine decay |
| 안정화 | gradient norm clipping 1.0 |
| 수치 형식 | 학습 BF16 autocast, validation·test FP32 |
| Seed | 0, 단일 seed |
| Best 선정 | validation 전체에서 10개 관찰 시점 정확도 평균이 가장 높은 epoch |
| Validation batch | 512 |
| Test batch | **1** |

클래스 및 label 순서는 다음과 같습니다.

```text
cat, dog, rabbit, elephant, fish,
car, bus, bicycle, airplane, train,
chair, table, clock, cup, umbrella,
tree, flower, mushroom, cloud, mountain
```

입력 순서, 정규화, 공식 분할은 Mamba와 동일하게 맞추었습니다. 검증 배치와 수치 형식 등 세부 실행 조건은 위 표대로 기록해 비교합니다.

## 평가 기준과 결과 해석

전체 점 수가 N일 때 10%, 20%, …, 100%에서 앞의 `max(1, ceil(N×f))`개 점을 관찰합니다. 전체 **stroke 수가 아닌 점 수**를 기준으로 합니다. 같은 점 수가 반복되는 관찰 시점은 기존 예측을 재사용합니다.

현재 최대 softmax 확률이 **0.90 이상**인 첫 관찰 시점에서 예측을 확정합니다. 끝까지 임계값에 도달하지 못하면 100%에서 확정합니다. 별도의 확률 보정은 적용하지 않습니다.

| 지표 | 정의 |
| --- | --- |
| Stopping Accuracy | 정지 시점 예측이 정답인 스케치 비율 |
| Mean Earliness | 정지한 명목 관찰 비율 f의 평균; **작을수록 일찍 확정** |
| Cumulative FLOPs | 각 스케치에서 정지까지 실행한 모델 연산량의 합을 낸 뒤 평균 |
| Cumulative Latency | 각 스케치에서 정지까지 소요된 추론 시간을 합한 뒤 평균 |
| 관찰률별 정확도 | 조기 정지와 무관하게 전체 test 스케치의 각 시점 정확도 |

기본 평가에서는 다음 두 방식을 각각 실제 실행합니다.

| 방식 | 실행 내용 |
| --- | --- |
| `recompute` | 매 관찰 시점마다 초기 상태에서 prefix 전체를 다시 처리 |
| `stream_chunk` | 이전 hidden state를 유지하고 새 점들을 하나의 chunk로 처리 |
| `stream_token` (선택) | hidden state를 유지하며 새 점을 한 점씩 호출; Mamba의 한 점씩 호출 방식과 비교할 때 사용 |

상태는 스케치가 바뀔 때 초기화합니다. 평가 결과에는 방식 간 정지 시점·예측 일치 여부도 기록합니다. FP32라도 실행 방식에 따른 수치 오차로 0.90 근처에서 결정이 달라질 수 있으므로 일치율을 함께 확인합니다.

연산량은 팀의 관례대로 **MAC 1회=1 FLOP**인 행렬 연산 추정치입니다. 기본 모델의 길이 T prefix 한 번 비용은 다음과 같습니다.

```text
F(T) = 787,200 × T + 5,120
```

입력 projection, GRU의 입력·재귀 행렬 곱, 관찰 시점의 마지막 점 분류 head 1회를 포함합니다. Bias, gate의 원소별 곱셈, LayerNorm, sigmoid/tanh, softmax 등은 제외합니다. `recompute`는 정지까지 서로 다른 prefix 비용을 합하고, streaming은 새로 처리한 점 수의 비용과 각 readout의 head 비용을 합합니다. 다른 모델과 비교할 때 FLOPs에 포함한 연산 범위도 함께 제시하세요.

Latency는 GPU 동기화 후 `time.perf_counter`로 측정하며 Python 모델 호출, forward, softmax·최대값, 예측 확률·클래스의 CPU 읽기를 포함합니다. 데이터 로딩·정규화·입력의 사전 GPU 적재, 상태 초기화용 할당, 스케치 작성 대기, FLOPs 계산, warmup은 제외합니다. 기본 warmup은 100개 스케치입니다. 최종 평가는 test 전체 50,000개를 사용합니다.

계산량이 줄어도 GPU 호출 횟수나 짧은 커널 실행 비용 때문에 latency가 함께 줄어든다고 보장할 수 없습니다. 각 방식을 동일 GPU에서 별도로 측정한 결과를 보고합니다.

## 결과 위치와 재실행

정식 결과 디렉터리는 `~/runs/gru2_20cls`입니다. 학습 로그, history, 학습 요약, `best.pt`, 재개용 `last.pt`와 test 평가 결과를 저장합니다. 팀에 공유할 때는 설정 파일과 평가 환경, 두 실행 방식의 결과를 함께 전달하세요.

학습이 완료된 뒤 평가만 다시 실행하려면 다음 명령을 사용합니다.

```bash
cd ~/gru_baseline
```

```bash
source ~/venvs/qd/bin/activate
```

```bash
python -m qd_gru.evaluate --config configs/gru_20cls.yaml
```

의도적으로 처음부터 별도 학습을 하려면 설정 파일을 복사하고 `run_name`을 바꿉니다. 기존 실행의 모델 구조·배치·epoch 수 등을 바꾸어 같은 체크포인트에 이어 학습하지 않습니다.

## 출처

- 데이터·캐시 및 공통 유틸은 사용자가 제공한 [tony3ynot/quickdraw-early-classification](https://github.com/tony3ynot/quickdraw-early-classification)의 코드를 바탕으로 구성했습니다.
- 데이터는 Google 배포 [Sketch-RNN QuickDraw dataset](https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset)을 사용합니다.
- 이 패키지의 GRU 구조·학습·평가 코드는 해당 데이터 규약과 팀의 baseline 평가 기준에 맞춘 구현입니다.
