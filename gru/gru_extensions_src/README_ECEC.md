# GRU–ECEC 실행 안내

완료한 2-layer GRU의 가중치를 고정하고 ECEC 정지 규칙을 적용합니다. 기존 baseline을 다시 학습하지 않으며, 기존 `~/runs/gru2_20cls` 파일을 바꾸지 않습니다. 별도 폴더 `~/gru_ecec`에서 실행합니다.

이 패키지의 새 알고리즘에 대한 실제 L4 결과는 아직 없습니다. 현재 제작 환경에는 PyTorch/GPU가 없어 GPU 실행 검증은 VM의 smoke 명령으로 진행해야 합니다. 수식·정지 정책·집계의 NumPy 검사와 문법 검사는 통과했습니다.

## 1. ZIP 업로드와 압축 해제

`QuickDraw_GRU_ECEC.zip`을 컴퓨터에 다운로드한 뒤, Mamba·GRU를 실행했던 Google Cloud VM의 일반 SSH 창에서 파일 업로드 기능으로 홈 디렉터리에 올립니다. 아래 명령은 하나씩 실행합니다.

```bash
ls -lh ~/QuickDraw_GRU_ECEC.zip
```

```bash
python3 -m zipfile -e ~/QuickDraw_GRU_ECEC.zip ~
```

## 2. tmux에서 기존 환경 활성화

```bash
tmux new -s gru_ecec
```

세션이 이미 있다는 메시지가 나오면 새 작업을 중복 실행하지 말고 `tmux attach -t gru_ecec`로 기존 화면을 확인합니다. tmux 안에서 다음을 각각 실행합니다.

```bash
cd ~/gru_ecec
```

```bash
source ~/venvs/qd/bin/activate
```

```bash
nvidia-smi
```

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

`CUDA: True`와 GPU 이름을 확인합니다. 기존에 학습을 마친 환경의 PyTorch·드라이버를 재설치하지 않습니다. 두 패키지는 같은 GPU의 측정값을 비교하므로 순서대로 실행합니다. 스크립트도 다른 GRU 실험과 동시에 실행되는 것을 잠금으로 막습니다.

## 3. 기존 baseline과 데이터 확인

```bash
ls -lh ~/runs/gru2_20cls/best.pt
```

```bash
python -m qd_gru.data --config configs/ecec.yaml
```

기본 경로는 다음과 같습니다. 경로가 다르면 `configs/ecec.yaml`에서 대응하는 값을 수정합니다.

| 내용 | 기본 경로 |
|---|---|
| 고정할 baseline 체크포인트 | `~/runs/gru2_20cls/best.pt` |
| 공식 원본 | `~/data/quickdraw/sketchrnn` |
| baseline과 공유할 데이터 캐시 | `~/data/quickdraw/cache` |
| 새 비교 결과 | `~/runs/gru2_20cls_ecec` |

데이터 합계는 train 1,400,000 / valid 50,000 / test 50,000개입니다. 같은 클래스 순서·최대 길이·train 정규화 상수를 사용하며, 기존 데이터 캐시를 재사용합니다. 패키지에는 QuickDraw 데이터나 baseline 가중치를 중복 포함하지 않았습니다.

실제 실행 없이 사용할 경로와 계획을 확인할 수도 있습니다.

```bash
bash scripts/run_ecec.sh --plan
```

## 4. 작은 GPU 시험 실행

```bash
bash scripts/smoke_ecec.sh
```

단위 검사 후, 기존 baseline으로 validation 1,000개와 test 64개에 대한 진단을 수행합니다. ECEC 통계 추정·임계값 선택·실제 온라인 평가·보고서 생성까지 점검하며, 결과는 `gru2_20cls_ecec_smoke_…`라는 별도 디렉터리에 저장합니다. 작은 표본의 정확도를 정식 실험 결과로 보고하지 않습니다. 오류가 있으면 정식 실행 전에 해결합니다.

## 5. 전체 실험 실행

```bash
bash scripts/run_ecec.sh
```

기본 실행은 다음 세 조건을 같은 분류 모델로 비교합니다.

| 조건 | 설명 |
|---|---|
| Baseline + Fixed 0.90 | 최대 softmax 확률이 0.90 이상이면 정지 |
| Baseline + ECEC | 과거 예측들의 조건부 혼동 통계를 융합한 점수로 정지 |
| Baseline + Validation-matched fixed | ECEC와 같은 validation 정확도 이상을 달성하는 후보 중 가장 이른 고정 임계값 |

세 번째 조건의 목표 정확도와 임계값도 test를 보기 전에 정합니다. 목표를 달성할 수 없다면 가능한 최대 validation 정확도의 후보를 사용하고, 목표 미달 사실을 선택 기록에 남깁니다. test 정확도가 정확히 같아지는 것을 보장하는 비교가 아닙니다.

실행 순서는 validation 예측 수집 → 클래스별 40/40/20 분할 → 적합 20,000개로 조건부 혼동 표 계산 → tune 20,000개로 임계값 선택 → audit 10,000개에서 확인 → 정책 저장 → 전체 test 50,000개 평가입니다. 각 정책을 `recompute`와 `stream_chunk` 두 방식으로 실제 실행합니다. ECEC는 신경망 재학습 없이 실행하지만, 전체 예측 수집과 여러 정책의 batch 1 평가에는 시간이 필요합니다.

기본 비용 함수는 `0.8 × (1 − 정지 정확도) + 0.2 × 평균 관찰 비율`입니다. ECEC 표는 `[관찰 시점, 예측 클래스, 실제 클래스]` 전체를 사용하며, 예측 클래스가 바뀌었다고 누적 상태를 초기화하지 않습니다. 같은 점 수의 prefix를 다시 보는 경우에는 증거를 추가하지 않습니다. 상세 수식과 원논문과의 차이는 `METHODS.md`에 있습니다.

## 6. 연결 끊기·재개

학습/평가를 계속 돌리고 SSH 화면에서 나오려면 **Ctrl+B를 누르고 손을 뗀 다음 D**를 누릅니다. VM은 켜 두어야 합니다.

다시 들어갈 때:

```bash
tmux attach -t gru_ecec
```

VM 재부팅 등으로 작업 자체가 종료되었다면 같은 정식 실행 명령을 다시 실행합니다. 유효한 예측 캐시는 재사용하지만, 중간에 끝난 온라인 latency 평가는 다시 실행합니다. 이미 실행 중인 tmux가 있다면 먼저 그 화면을 확인합니다.

체크포인트·데이터·관찰률·배치·장치·소프트웨어가 달라지면 오래된 예측 캐시는 거부합니다. 설정을 의도적으로 바꿔 별도 실험을 하려면 `experiment.output_dir`를 새 이름으로 바꿉니다. 이 문제를 해결하려고 원본 데이터 캐시나 기존 baseline 결과를 지우지 않습니다.

## 7. 결과 보기·다운로드

```bash
cat ~/runs/gru2_20cls_ecec/comparison.md
```

카톡에 공유할 요약은 다음 파일입니다.

```bash
cat ~/runs/gru2_20cls_ecec/kakao_summary.txt
```

주요 산출물:

| 파일 | 내용 |
|---|---|
| `comparison.md` / `comparison.json` | 정책별 정확도·관찰 비율·실측 latency·연산 추정·비교 변화량 |
| `kakao_summary.txt` | 공유용 텍스트 |
| `baseline_frozen_policies.json` | test 전에 고정한 표·임계값·선택 정보 |
| `baseline_validation_partition.npz` | 적합/tune/audit의 원래 validation 표본 번호 |
| `*_records.npz` | 각 test 스케치의 실제 정지·연산·시간 기록 |
| `prediction_cache/` | 체크포인트·데이터에 묶인 prefix 예측 캐시 |
| `figures/` | matplotlib이 있으면 생성하는 비교 그림 |

PNG 그림이 필요하고 matplotlib이 없다면, 활성화한 가상환경에서 `uv`가 설치되어 있을 때 다음을 실행할 수 있습니다. 수치 보고서는 matplotlib 없이도 생성됩니다.

```bash
uv pip install 'matplotlib>=3.8,<4'
```

이미 평가가 끝났다면 GPU 추론을 다시 하지 않고 그림·보고서만 생성합니다.

```bash
python -m qd_exp.report --result ~/runs/gru2_20cls_ecec/comparison.json
```

다운로드할 결과 압축파일 만들기:

```bash
python -m qd_exp.pack_results --results ~/runs/gru2_20cls_ecec --output ~/gru_ecec_results.tar.gz
```

이 압축에는 보고서·개별 측정 기록·선택된 모델 가중치를 넣고 다시 만들 수 있는 큰 prediction cache는 제외합니다.

SSH의 파일 다운로드 기능에 `/home/yehwon0106/gru_ecec_results.tar.gz`를 입력합니다. 계정 이름이 다르면 자신의 홈 경로를 사용합니다.

## 해석 범위

분류 모델은 FP32, batch size 1로 평가합니다. ECEC의 통계·융합은 NumPy float64로 계산합니다. 네 가지 공통 지표와 함께 관찰률별 정확도·평균 softmax confidence·ECE15·Harmful Gap을 기록합니다. 캐시 생성 시간을 온라인 latency로 대신하지 않습니다. 연산량은 모델 행렬 MAC과 정지 정책 산술 연산을 별도로 기록하고 합계 추정치도 제공합니다.

ECEC 점수는 상관된 GRU 출력들을 융합하므로 보장된 정답 확률이 아닙니다. Harmful Gap도 관측 지표이며 AGC와 같은 통계적 위험 보장을 주장하지 않습니다. 기존 baseline 체크포인트 선정에 공식 validation 전체가 이미 사용되었으므로, 이번 역할 분할은 모델 선택으로부터 독립적인 새 데이터라는 뜻이 아닙니다. 예전 baseline의 92.27%·51.48%는 참고 기록이며, 새 실험의 baseline 비용은 같은 평가 코드에서 다시 측정합니다.
