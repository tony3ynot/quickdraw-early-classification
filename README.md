# Learning When to Stop: Supervision and Prediction History in Early Sketch Classification

'딥러닝의 기초' 파이널 프로젝트 코드 (Seojin Lee, Yewon Son, Juyong Park, Seongwook Jeong).

QuickDraw 스케치를 그리는 도중에 클래스를 맞히는 조기 분류 문제에서, **언제 멈출지**를 정하는 정지 점수를 비교한다. 분류 모델 7개(GRU 2, Mamba 3, Transformer 2)를 고정해 두고, 현재 정답 여부(Correctness) 또는 손해를 보는 오류(Harmful Risk)를 예측하는 작은 MLP를 학습한 뒤, AGC(accumulated accuracy-gap control)로 시점별 threshold를 보정해 Max Softmax와 비교한다.

## 폴더 구성

```text
qd/                  공통 코드 + Mamba
  data.py              데이터 다운로드, 전처리 캐시, 관찰 시점 → 점 개수 (모든 모델 공통)
  model.py, train.py   2-layer Mamba 분류기, CE / ELECTS / fixed-weight 학습
  evaluate.py, flops.py  조기 예측 평가, 상태 유지·재추론 비용 측정
  dump.py              관찰 시점별 분류 출력 저장
  optimal_stopping.py  Deep Optimal Stopping
  stop_report.py, policies.py  정지 정책 비교, 지표
  agc.py               Conditional AGC (transformer/qd/agc.py와 같은 구현)
  stop_scores.py       정지 점수 실험 B0~B4 (모든 분류 모델 공통)
transformer/         Transformer CE / KD (별도 qd 패키지, 이 폴더 안에서 실행)
gru/                 GRU CE / Ranking, ECEC, GRU의 B0~B4 (독립 프로젝트 3개, 각 폴더 안에서 실행)
analysis/analyze.py  저장된 출력으로 논문 5~6절 수치 계산 (Table 3, 4, 5a)
configs/             Mamba 학습 설정, 정지 점수 실험 설정 (7개 모델)
data_splits/         valid 50,000개의 내부 분할 (head 선택 10k / screening 20k / calibration 20k)
scripts/             환경 설치, 학습·평가 실행 스크립트 (Mamba), demo.sh (빠른 실행 확인)
tests/               미래 정보 미사용 검사
results/             논문에 쓴 결과 원본 (작은 파일만)
```

## 논문과 코드의 대응

| 논문 | 코드 | 결과 |
|---|---|---|
| 3.1 공통 벤치마크 (데이터, 관찰 시점) | `qd/data.py` (`build_cache`, `prefix_lengths`) | |
| 3.2 Transformer KD, Table 2 Transformer 행 | `transformer/qd/study.py` | `results/transformer/stopping_results.csv` |
| 3.3 Mamba ELECTS, DOS, fixed-weight, Table 2 Mamba 행, Fig. 1(c) | `qd/train.py`, `qd/optimal_stopping.py`, `qd/stop_report.py`, `configs/mamba_20cls*.yaml` | `results/mamba2_20cls*/`, `results/mamba_algorithms.md` |
| 3.4 GRU ranking loss, ECEC, Table 2 GRU 행 | `gru/gru_baseline/`, `gru/gru_extensions_src/` (`qd_exp/ranking_loss.py`, `qd_exp/ecec.py`) | |
| 4 정지 점수 head, 식 (5)~(8) | `qd/stop_scores.py` (`targets`, `build_features`, `ScoreHead`) | |
| 4.3 AGC | `qd/agc.py` | |
| 5 Table 3, Fig. 3 | `qd/stop_scores.py` + `configs/stop_score_study_*.yaml` (GRU는 `gru/gru_stop_score_study/`) → `analysis/analyze.py` | `results/stop_score_study/` |
| 5.5~5.6 Table 4, Fig. 4, Fig. 5 | `analysis/analyze.py` | |
| 6 Table 5(a) | `analysis/analyze.py` | |
| 6 Table 5(b) | Mamba `qd/evaluate.py`, Transformer `transformer/qd/study_evaluate.py`, GRU `gru/gru_extensions_src/qd_exp/online.py` | `results/mamba2_20cls/eval_test.md`, `results/transformer/stopping_results.csv` |

## 환경

분류 모델 학습과 평가는 NVIDIA L4 1장, Ubuntu 22.04, Python 3.10, PyTorch 2.8.0 (CUDA 12.8)에서 했다.

```bash
bash scripts/setup_env.sh                 # Mamba + 정지 점수 실험용 (~/venvs/qd)
bash transformer/scripts/bootstrap_agc_kd.sh   # Transformer용 (~/venvs/qd-transformer)
# GRU는 Mamba와 같은 ~/venvs/qd 환경을 쓴다 (gru/*/requirements.txt)
```

저장된 출력으로 수치만 다시 계산할 때는 GPU가 필요 없다.

```bash
pip install -r requirements.txt
```

## 데이터

공식 [Sketch-RNN QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset) 파일(`gs://quickdraw_dataset/sketchrnn/<class>.npz`)을 쓰고, 파일에 들어 있는 공식 분할을 그대로 쓴다. 20개 클래스, 클래스당 train 70,000 / valid 2,500 / test 2,500. 아래 명령이 다운로드와 전처리 캐시 생성을 한다 (`~/data/quickdraw/`).

```bash
python -m qd.data --config configs/mamba_20cls.yaml
```

## 빠른 실행 확인 (GPU 불필요, 약 1분)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
bash scripts/demo.sh
```

학습 없이 저장된 가중치와 출력만으로 다음을 실행한다.

1. 정지 점수 입력 특징이 미래 시점을 쓰지 않는지 검사
2. Transformer 단위 테스트 42개
3. 실제 test 스케치(자전거, 우산)를 10개 관찰 시점에서 분류하고 Fixed 0.9와 AGC가 멈추는 시점 표시. 자전거는 바퀴 하나만 보이는 10~20%에서 `clock`으로 예측되다 30%에서 `bicycle`로 바뀐다. KD 모델은 30%에서 0.99로 확신해 Fixed 0.9는 바로 멈추지만 AGC는 30%를 허용하지 않는다 (3.2절).
4. 논문 Table 3, 4, 5(a) 계산

## 실행 순서

### 1. 분류 모델 학습과 초기 정지 정책 (3절, Table 2)

```bash
# Mamba CE → test 평가 (상태 유지 / 재추론 비용 포함)
python -m tests.test_causality
bash scripts/run_baseline.sh configs/mamba_20cls.yaml
python -m qd.dump --config configs/mamba_20cls.yaml

# Mamba ELECTS, 그 뒤 정지 head / DOS 비교
bash scripts/run_elects.sh
bash scripts/post_elects.sh

# Mamba fixed-weight (ELECTS의 평균 정지 분포를 모든 스케치에 고정)
bash scripts/run_baseline.sh configs/mamba_20cls_fixedstop.yaml
python -m qd.dump --config configs/mamba_20cls_fixedstop.yaml
python -m qd.stop_report --config configs/mamba_20cls_fixedstop.yaml --reference mamba2_20cls

# Transformer CE + KD, Fixed 0.9 / AGC (transformer/README.md 참고)
cd transformer && bash scripts/launch_agc_kd.sh && cd ..

# GRU CE, Ranking (λ = 6), ECEC, tuned fixed (gru/README.md 참고)
bash gru/gru_baseline/scripts/run_baseline.sh configs/gru_20cls.yaml
bash gru/gru_extensions_src/scripts/run_ecec.sh                 # CE GRU + ECEC, tuned fixed
bash gru/gru_extensions_src/scripts/run_ranking.sh              # Ranking GRU 학습
bash gru/gru_extensions_src/scripts/run_ranking_with_ecec.sh    # Ranking GRU + ECEC, tuned fixed
```

Mamba 학습은 L4에서 30 epoch에 약 3시간 걸린다. 진행 상황은 `tail -f ~/runs/<run_name>/train.log`로 본다.

### 2. 정지 점수 B0~B4 (4~5절, Table 3)

분류 모델은 다시 학습하지 않는다. 저장된 시점별 logits로 head를 학습하고 AGC로 보정한다. 모델마다 5분 안팎.

```bash
python -m tests.test_stop_features            # 입력 특징이 미래 시점을 쓰지 않는지 확인
bash scripts/run_stop_score_study_mamba.sh    # Mamba 3개
python -m qd.stop_scores --config configs/stop_score_study_transformer.yaml --save-raw
python -m qd.stop_scores --config configs/stop_score_study_transformer_kd.yaml --save-raw
bash gru/gru_stop_score_study/scripts/run_study.sh --model both   # GRU 2개 (logits 저장부터)
```

Transformer의 head 학습용 train logits는 먼저 `transformer/export_train_logits.py`로 만든다 ([results/stop_score_study/README.md](results/stop_score_study/README.md)).

### 3. 논문 수치 계산 (5~6절)

```bash
python analysis/analyze.py outputs/gru_calibration_raw.tar.gz --results results --out analysis/out
```

CPU에서 30초 정도 걸린다. 출력:

```text
91 policies, max risk 2.95%
Earlier than B0: 26/28, also more accurate: 16
```

`analysis/out/summary.csv`가 Table 3, `paired_means.csv`가 Table 4, `high_scores.csv`가 Fig. 4, `calibration.csv`가 Fig. 5의 값이다. `outputs/gru_calibration_raw.tar.gz`(GRU 두 모델의 test 예측과 정책 기록)는 제출 zip에만 있다.

## 평가 정의 (팀 공통)

- 관찰 시점: 스케치 전체 점 개수 N의 10%, 20%, ..., 100%. 시점 k에서는 앞에서부터 `max(1, ceil(N·k/10))`개 점을 본다.
- Stopping Accuracy(SA): 멈춘 시점 예측의 정확도. Mean Observation(MO): 멈춘 시점 관찰 비율의 평균.
- Harmful Gap(HG): 완성 스케치에서는 맞지만 멈춘 시점에서는 틀린 비율.
- AGC: α = 0.03, δ = 0.01, grid 0.001. screening 20,000개로 후보를 찾고 calibration 20,000개로 뒤 시점부터 검정한다.
- 비용: test 50,000개, batch size 1, FP32, NVIDIA L4. MAC 1회를 1로 센다.

## GitHub에 없는 파일

크기 때문에 GitHub에는 올리지 않고 제출 zip에만 넣었다.

| 파일 | 위치 |
|---|---|
| QuickDraw 원본과 전처리 캐시 | `python -m qd.data`가 내려받는다 |
| Transformer 체크포인트 2개 | 제출 zip의 `transformer/models/` |
| Mamba 체크포인트 3개 (CE, ELECTS, fixed-weight, 모두 epoch 28) | 제출 zip의 `checkpoints/mamba/<run_name>/best.pt`. 평가·출력 저장은 `--checkpoint`로 지정하거나 `~/runs/<run_name>/`에 복사한다. 예: `python -m qd.evaluate --config configs/mamba_20cls.yaml --checkpoint checkpoints/mamba/mamba2_20cls/best.pt` |
| GRU 체크포인트 2개 (CE epoch 18, Ranking epoch 22) | 제출 zip의 `checkpoints/gru/<run_name>/best.pt`. GRU 코드는 `~/runs/<run_name>/best.pt`를 읽으므로 그 위치에 복사한다. `gru/gru_stop_score_study/configs/`의 SHA-256과 일치한다 |
| 정지 점수 head 84개 | 제출 zip의 `checkpoints/stop_heads/` |
| 정지 점수 실험 원본 출력 (Transformer 2, Mamba 3) | 제출 zip의 `outputs/stop_score_raw/`. 분류 모델 logits, head 출력, AGC 검정 기록. 구성은 각 폴더의 `raw/README.txt` |
| 정지 점수 실험 원본 출력 (GRU 2) | 제출 zip의 `outputs/gru_calibration_raw.tar.gz`. test·valid logits, 정책, 정지 기록 |
| Transformer valid/test 시점별 예측 | 제출 zip의 `outputs/transformer_traces/` (`configs/stop_score_study_transformer*.yaml`이 읽는다) |
| 새로 실행할 때의 출력 | 각 실행이 `~/runs/`에 저장 |

## 참고 문헌

- Ringel et al., *Early Time Classification with Accumulated Accuracy Gap Control*, ICML 2024. 코드 [liranringel/etc](https://github.com/liranringel/etc)
- Becker, Cheridito, Jentzen, *Deep Optimal Stopping*, JMLR 2019
- Rußwurm et al., *End-to-end learned early classification of time series for in-season crop type mapping*, ISPRS 2023 (ELECTS)
- Lv et al., *An effective confidence-based early classification of time series*, IEEE Access 2019 (ECEC)
- Ma, Sigal, Sclaroff, *Learning activity progression in LSTMs for activity detection and early detection*, CVPR 2016
- Gu & Dao, *Mamba*, COLM 2024. 코드 [state-spaces/mamba](https://github.com/state-spaces/mamba)
- Ha & Eck, *A Neural Representation of Sketch Drawings*, ICLR 2018
