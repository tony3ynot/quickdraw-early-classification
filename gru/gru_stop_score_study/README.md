# GRU 기반 B0~B4 후속 실험

학습이 끝난 **GRU Baseline과 Ranking Loss GRU를 고정**하고, Transformer·Mamba에 적용한 것과 같은 정지 점수 비교를 실행합니다. 기존 GRU를 다시 30 epoch 학습하지 않습니다. 각 GRU에서 작은 정지 점수 MLP를 B1~B4 × seed 세 개, 총 12회 학습합니다. 두 GRU를 모두 실행하면 head 학습은 총 24회입니다.

최신 제공 소스의 특징 정의와 head 학습 설정을 참고하고, **팀이 사용한 AGC 코드와 validation 분할 파일을 그대로 포함**했습니다. 실제 GRU 성능은 사용자의 VM에서 실행한 뒤 생성됩니다. 제작 환경에는 PyTorch와 GPU가 없어 실제 GPU 실행은 확인하지 못했으므로 정식 실행 전에 아래 smoke 진단을 거쳐야 합니다.

## 비교 조건

| 조건 | 정지 점수 학습 목표 | 입력 | AGC에 넣는 점수 |
|---|---|---|---|
| B0 | 학습 없음 | 현재 Max Softmax | 최대 softmax |
| B1 | Correctness | 현재 특징 52개 | 현재 예측이 정답일 점수 q_C |
| B2 | Correctness | 현재와 과거 이력 특징 63개 | q_C |
| B3 | Harmful Risk | 현재 특징 52개 | 낮은 위험 점수 1−q_H |
| B4 | Harmful Risk | 현재와 과거 이력 특징 63개 | 1−q_H |

Correctness는 현재 예측이 맞는지, Harmful Risk는 완성 스케치에서는 맞히지만 현재 멈추면 틀리는지를 학습합니다. ECEC는 이전 실험의 정지 정책이므로 별도 backbone으로 추가하지 않습니다.

## 사용할 기존 파일

| 항목 | 기본 경로 |
|---|---|
| Baseline GRU | `~/runs/gru2_20cls/best.pt` |
| Ranking Loss GRU | `~/runs/gru2_20cls_rank_lam6/best.pt` |
| 공식 QuickDraw 데이터와 기존 캐시 | `~/data/quickdraw/` 아래 기존 파일 |
| 기존 Python 환경 | `~/venvs/qd/bin/python` |
| 새 예측 캐시 | `~/runs/gru_stop_score_study/predictions/` |
| Baseline 후속 결과 | `~/runs/gru_stop_score_study/gru_baseline/` |
| Ranking 후속 결과 | `~/runs/gru_stop_score_study/gru_ranking/` |

기존 학습 결과와 새 후속 실험 결과는 다른 위치에 저장합니다. 기존 데이터나 가중치를 지울 필요가 없습니다. 데이터 위치는 `configs/gru_backbone.yaml`, 모델별 가중치·출력 위치는 `configs/stop_score_gru_baseline.yaml`과 `configs/stop_score_gru_ranking.yaml`에서 확인합니다. 기본 설정은 이미 공유한 두 체크포인트와 공유 validation 분할의 SHA-256에 묶여 있으므로, 식별 정보가 다르다는 오류가 나면 먼저 같은 파일을 사용하고 있는지 확인합니다.

## 1 ZIP 업로드와 압축 해제

`QuickDraw_GRU_StopScore_B0_B4.zip`을 컴퓨터에 다운로드한 뒤, VM의 일반 SSH 창에서 파일 업로드 기능으로 홈 디렉터리에 올립니다.

```bash
ls -lh ~/QuickDraw_GRU_StopScore_B0_B4.zip
```

```bash
python3 -m zipfile -e ~/QuickDraw_GRU_StopScore_B0_B4.zip ~
```

아래 패키지 폴더가 생성됩니다.

```bash
cd ~/gru_stop_score_study
```

## 2 기존 환경과 실행 계획 확인

```bash
nvidia-smi
```

```bash
~/venvs/qd/bin/python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

NVIDIA L4와 `CUDA: True`를 확인합니다. 스크립트는 기존 가상환경의 Python을 사용하므로 별도의 `python` 명령이 없는 SSH 창에서도 실행할 수 있습니다. 기존에 정상 동작한 PyTorch와 드라이버를 재설치하지 않습니다.

추가로 SciPy 등 필요한 패키지를 확인합니다.

```bash
bash scripts/check_env.sh
```

SciPy만 없다는 메시지가 나오고 `uv`가 설치되어 있다면 기존 환경에 SciPy만 추가합니다.

```bash
uv pip install --python ~/venvs/qd/bin/python 'scipy>=1.10'
```

먼저 실제 예측·학습을 시작하지 않는 실행 계획을 확인합니다.

```bash
bash scripts/run_study.sh --model baseline --plan
```

두 모델을 모두 실행할 계획이면 다음 명령으로 경로를 확인합니다.

```bash
bash scripts/run_study.sh --model both --plan
```

## 3 작은 GPU 진단

```bash
bash scripts/run_study.sh --model baseline --smoke
```

작은 진단은 예측 추출, 특징 생성, head 학습, AGC와 보고서 생성의 연결을 확인하기 위한 것입니다. 진단 출력은 정식 결과와 구분되며, 작은 표본의 수치를 정식 test 결과로 보고하지 않습니다. 오류가 발생하면 정식 실행 전에 원인을 확인합니다.

진단은 train 256 / valid 600 / test 64개와 hidden 16·seed 0의 축소 head를 사용합니다. Valid 600개는 공유된 세 역할에서 각각 200개씩 고릅니다. 진단 결과는 `~/runs/gru_stop_score_study/smoke/gru_baseline_smoke/`, 진단 예측은 같은 `smoke/predictions/` 아래에 저장합니다. 정식 실험의 hidden 128·seed 세 개와 구분됩니다.

Ranking까지 사용할 경우 해당 모델도 진단합니다.

```bash
bash scripts/run_study.sh --model ranking --smoke
```

## 4 정식 후속 실험

SSH 연결이 끊겨도 작업이 유지되도록 tmux를 엽니다.

```bash
tmux new -s gru_stop_scores
```

tmux 안에서 Baseline부터 실행합니다.

```bash
cd ~/gru_stop_score_study
bash scripts/run_study.sh --model baseline
```

완료한 뒤 Ranking Loss GRU에서도 같은 실험을 실행합니다.

```bash
bash scripts/run_study.sh --model ranking
```

처음부터 두 모델을 차례대로 실행하려면 위 두 명령 대신 다음 하나를 사용합니다.

```bash
bash scripts/run_study.sh --model both
```

`--model`을 생략하면 Baseline이 기본입니다. 같은 GPU에서 여러 실험을 중복 실행하지 않습니다.

각 모델이 끝나면 `COMPLETE: .../summary.md`가 나오며, `--model both`에서는 첫 번째 메시지 뒤에도 Ranking 실험이 계속됩니다. 마지막 `All requested GRU B0-B4 studies completed` 메시지까지 확인한 뒤 VM을 종료합니다.

실행 흐름은 **경로·데이터 검증 → train·valid·test 예측 추출 → 정지 점수 head 학습 → AGC 보정 → test 평가와 보고서 생성**입니다. Train 1,400,000개는 head 학습에만 사용하고, valid는 원본 공유 파일의 model selection 10,000 / screening 20,000 / calibration 20,000개 역할을 따릅니다. 기본 학습 실험에는 실제 온라인 latency 측정을 자동으로 포함하지 않습니다.

이번에 새로 학습하는 것은 3 epoch 상당의 작은 MLP입니다. 다만 모델당 head 12회와 전체 train 예측 추출, AGC·bootstrap 분석이 포함되므로 전체 작업이 즉시 끝나는 것은 아닙니다. 소요 시간은 실행 로그로 확인합니다.

## 5 연결 끊기와 중단

실행을 유지한 채 화면에서 나오려면 **Ctrl+B를 누르고 손을 뗀 뒤 D**를 누릅니다. VM은 켜 둡니다. 다시 들어갈 때는 다음을 실행합니다.

```bash
tmux attach -t gru_stop_scores
```

실행 중인 화면에서 **Ctrl+C**를 누르면 작업을 중단합니다. 재실행 시 기존 예측 캐시의 식별 정보와 완료 상태를 검사합니다. 같은 이름으로 seed·데이터·특징·학습 설정을 바꾸어 기존 결과와 섞지 않습니다. 다른 설정은 별도 출력 경로를 사용합니다.

예측 추출은 저장한 진행 지점에서 이어가고, 학습 완료한 head와 보정 완료한 정책은 재사용합니다. 학습 도중 중단된 head 하나는 처음부터 다시 학습합니다. 이력 특징은 재생성하며, test 보고서·bootstrap은 다시 계산할 수 있습니다.

## 6 결과 확인

Baseline 결과:

```bash
cat ~/runs/gru_stop_score_study/gru_baseline/summary.md
```

```bash
cat ~/runs/gru_stop_score_study/gru_baseline/kakao_summary.txt
```

Ranking 결과:

```bash
cat ~/runs/gru_stop_score_study/gru_ranking/summary.md
```

| 산출물 | 내용 |
|---|---|
| `results.json` | B0~B4의 상세 수치, 설정과 seed별 기록 |
| `summary.md` | 공통 지표와 조건별 비교 |
| `kakao_summary.txt` | 카카오톡 공유용 요약 |
| head·정지 정책 기록 | 학습한 가중치와 고정한 시점별 threshold |
| 개별 평가 기록과 원본 출처 기록 | 표본별 정지 결과, 체크포인트·소스·분할의 식별 정보 |

B1~B4의 세 seed 전체 결과와 인증 상태를 함께 확인합니다. 인증 실패나 일부 시점의 정지 금지도 결과의 일부입니다. 이를 제외한 평균만 보고하면 전체 성능을 과대평가할 수 있습니다. 비교 목적과 지표 정의는 `METHODS.md`에 정리했습니다.

## 7 선택 사항 온라인 비용 측정

head 학습과 AGC가 완료된 뒤 실제 batch 1 추론 비용을 따로 측정할 수 있습니다. 기본은 첫 seed인 0입니다.

```bash
bash scripts/run_online.sh --model baseline --seed 0
```

```bash
bash scripts/run_online.sh --model ranking --seed 0
```

다른 seed의 비용도 필요하면 `--seed 1`, `--seed 2`를 각각 지정해 별도로 실행합니다. 온라인 측정은 여러 정책을 같은 test 표본에서 순차 실행하므로 추가 시간이 필요합니다. 정지 점수 head와 특징 생성·정지 판단을 포함하며, 예측 파일을 만드는 시간을 latency로 대신 사용하지 않습니다.

측정 결과는 모델 결과 폴더의 `online/seed0/online_measurements.json` 등 seed별 폴더에 저장합니다. 모든 seed를 한 번에 측정하려면 `--all-seeds`를 사용하며 `online/all_seeds/`에 저장합니다. `--limit 64`는 별도 진단 폴더에 저장하며 정식 latency가 아닙니다. Offline과 온라인 정지 결정의 일치율도 확인합니다.

## 8 결과 압축과 다운로드

Baseline 결과를 압축합니다.

```bash
~/venvs/qd/bin/python -m gru_stop.pack \
  --results ~/runs/gru_stop_score_study/gru_baseline \
  --output ~/gru_stop_score_baseline_results.tar.gz
```

Ranking 결과도 별도로 압축할 수 있습니다.

```bash
~/venvs/qd/bin/python -m gru_stop.pack \
  --results ~/runs/gru_stop_score_study/gru_ranking \
  --output ~/gru_stop_score_ranking_results.tar.gz
```

압축에는 지표·학습한 head·정지 정책·개별 평가 기록과 재현에 필요한 출처 정보를 넣고, 큰 예측·특징 캐시는 제외합니다. SSH의 파일 다운로드에 다음 경로를 입력합니다.

```text
/home/yehwon0106/gru_stop_score_baseline_results.tar.gz
```

```text
/home/yehwon0106/gru_stop_score_ranking_results.tar.gz
```

계정 이름이 다른 경우 자신의 홈 경로로 바꿉니다. 결과를 전달할 때 두 압축파일을 함께 보내면 Baseline과 Ranking에서 B0~B4의 효과를 비교할 수 있습니다.
