# Learning When to Stop

'딥러닝의 기초' 파이널 프로젝트 코드. 팀원: Seojin Lee, Yewon Son, Juyong Park, Seongwook Jeong

QuickDraw 스케치를 다 그리기 전에 클래스를 맞히는 문제에서, 언제 답을 내도 되는지를 정하는 정지 점수를 비교했다. 분류 모델 7개(GRU 2, Mamba 3, Transformer 2)는 고정해 두고, 그 위에 "지금 예측이 맞는가" 또는 "지금 멈추면 손해인가"를 맞히는 작은 MLP를 학습한 뒤 AGC로 시점별 threshold를 정해 Max Softmax와 비교했다.

## 바로 돌려보기

GPU 없이 1분 정도 걸린다. 학습은 하지 않고 저장해 둔 가중치와 출력만 쓴다.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
bash scripts/demo.sh
```

정지 점수 입력이 미래 시점을 안 쓰는지 검사하고, Transformer 테스트를 돌린 뒤, 실제 test 스케치 두 장을 시점별로 분류해서 Fixed 0.9와 AGC가 각각 어디서 멈추는지 보여준다. 마지막으로 논문 Table 3, 4, 5(a)의 수치를 다시 계산한다.

## 폴더

```text
qd/            공통 코드(데이터, AGC, 정지 점수 B0~B4)와 Mamba
transformer/   Transformer CE / KD. 이 폴더 안에서 실행
gru/           GRU CE / Ranking, ECEC, GRU의 B0~B4. 하위 폴더 3개를 각각 그 안에서 실행
analysis/      저장된 출력으로 논문 5~6절 수치 계산
configs/       Mamba 학습 설정, 정지 점수 실험 설정
data_splits/   valid 50,000개 내부 분할 (head 선택 10k / screening 20k / calibration 20k)
scripts/       환경 설치, 실행 스크립트
results/       논문에 쓴 결과 원본
```

제출 zip에는 GitHub에 없는 파일도 들어 있다.

- `transformer/models/`, `checkpoints/mamba/`, `checkpoints/gru/`: 분류 모델 7개의 체크포인트
- `checkpoints/stop_heads/`: 정지 점수 head 84개 (모델 7 × B1~B4 × seed 3)
- `outputs/`: 정지 점수 실험 때 저장한 시점별 logits, head 출력, AGC 기록

## 환경과 데이터

학습과 평가는 L4 GPU 1장, Ubuntu 22.04, Python 3.10, PyTorch 2.8.0에서 했다.

```bash
bash scripts/setup_env.sh                      # Mamba, GRU, 정지 점수 실험 (~/venvs/qd)
bash transformer/scripts/bootstrap_agc_kd.sh   # Transformer (~/venvs/qd-transformer)
python -m qd.data --config configs/mamba_20cls.yaml   # 데이터 다운로드와 캐시 생성
```

데이터는 공식 [Sketch-RNN QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset) 파일의 분할을 그대로 쓴다. 클래스당 train 70,000 / valid 2,500 / test 2,500개다.

## 처음부터 다시 돌리기

### 분류 모델 (논문 3절, Table 2)

```bash
# Mamba: CE, ELECTS, fixed-weight. 각각 L4에서 3시간 정도
bash scripts/run_baseline.sh configs/mamba_20cls.yaml
python -m qd.dump --config configs/mamba_20cls.yaml
bash scripts/run_elects.sh && bash scripts/post_elects.sh
bash scripts/run_baseline.sh configs/mamba_20cls_fixedstop.yaml
python -m qd.dump --config configs/mamba_20cls_fixedstop.yaml

# Transformer: CE와 KD 학습, Fixed 0.9 / AGC 평가까지 한 번에
cd transformer && bash scripts/launch_agc_kd.sh && cd ..

# GRU: CE, ECEC, Ranking, Ranking + ECEC
bash gru/gru_baseline/scripts/run_baseline.sh configs/gru_20cls.yaml
bash gru/gru_extensions_src/scripts/run_ecec.sh
bash gru/gru_extensions_src/scripts/run_ranking.sh
bash gru/gru_extensions_src/scripts/run_ranking_with_ecec.sh
```

학습을 건너뛰려면 체크포인트를 `~/runs/<run_name>/best.pt`에 복사한다 (`cp -r checkpoints/mamba/* checkpoints/gru/* ~/runs/`).

### 정지 점수 B0~B4 (4~5절, Table 3)

분류 모델은 고정하고 저장된 시점별 logits로 head만 학습한다. 모델당 5분 안팎.

```bash
bash scripts/run_stop_score_study_mamba.sh
python -m qd.stop_scores --config configs/stop_score_study_transformer.yaml --save-raw
python -m qd.stop_scores --config configs/stop_score_study_transformer_kd.yaml --save-raw
bash gru/gru_stop_score_study/scripts/run_study.sh --model both
```

Transformer는 head 학습용 train logits를 먼저 `transformer/export_train_logits.py`로 만들어야 한다 ([results/stop_score_study/README.md](results/stop_score_study/README.md)).

### 논문 수치 (5~6절)

```bash
python analysis/analyze.py outputs/gru_calibration_raw.tar.gz --results results --out analysis/out
```

`summary.csv`가 Table 3, `paired_means.csv`가 Table 4, `high_scores.csv`와 `calibration.csv`가 Fig. 4, 5의 값이다.

## 논문 절과 코드

| 논문 | 코드 |
|---|---|
| 3.2 Transformer KD | `transformer/qd/study_train.py` |
| 3.3 Mamba ELECTS, DOS | `qd/train.py`, `qd/optimal_stopping.py` |
| 3.4 GRU ranking loss, ECEC | `gru/gru_extensions_src/qd_exp/ranking_loss.py`, `ecec.py` |
| 4 정지 점수 head와 특징 | `qd/stop_scores.py` |
| 4.3 AGC | `qd/agc.py` (Ringel et al. 공개 구현과 대조: `transformer/scripts/verify_agc_reference.py`) |
| 6 비용 측정 | `qd/evaluate.py`, `transformer/qd/study_evaluate.py`, `gru/gru_extensions_src/qd_exp/online.py` |
