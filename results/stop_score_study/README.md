# 정지 점수 실험 (B0~B4) 결과

논문 4~5절(Table 3, Table 4, Fig. 3~5)의 원본 수치. 분류 모델 7개마다 폴더 하나다.

| 폴더 | 분류 모델 | 실행 코드 |
|---|---|---|
| `transformer_baseline/` | Transformer CE | `qd/stop_scores.py` + `configs/stop_score_study_transformer.yaml` |
| `transformer_kd/` | Transformer KD | `qd/stop_scores.py` + `configs/stop_score_study_transformer_kd.yaml` |
| `mamba_baseline/` | Mamba CE | `qd/stop_scores.py` + `configs/stop_score_study_mamba_baseline.yaml` |
| `mamba_elects/` | Mamba ELECTS | `qd/stop_scores.py` + `configs/stop_score_study_mamba_elects.yaml` |
| `mamba_fixedweight/` | Mamba fixed-weight | `qd/stop_scores.py` + `configs/stop_score_study_mamba_fixedweight.yaml` |
| `gru_baseline/` | GRU CE | `gru/gru_stop_score_study/` (`configs/stop_score_gru_baseline.yaml`) |
| `gru_ranking/` | GRU Ranking | `gru/gru_stop_score_study/` (`configs/stop_score_gru_ranking.yaml`) |

각 폴더의 `results.json`에는 조건(B0~B4)과 seed(0, 1, 2)마다 AGC threshold, test 지표(Stopping Accuracy, Mean Earliness, Harmful Gap, 최대 누적 Harmful Gap), AUROC, bootstrap 구간이 들어 있다. `summary.md`는 같은 내용을 표로 정리한 것이다.

## 논문 수치로 모으기

Table 3(세 seed 평균 ± 표본 표준편차)과 Table 4, 5절 본문의 수치는 `analysis/analyze.py`가 이 폴더의 `results.json`과 GRU 원본 출력을 읽어 계산한다.

```bash
python analysis/analyze.py outputs/gru_calibration_raw.tar.gz --results results --out analysis/out
```

`analysis/out/summary.csv`가 Table 3, `paired_means.csv`가 Table 4다. 논문은 AGC가 일부 시점을 정지 금지로 둔 seed도 빼지 않고 평균한다.

## 다시 실행하기

```bash
# Transformer: transformer/ 폴더에서 head 학습용 train 예측 생성
cd transformer
python export_train_logits.py --output ~/runs/transformer_handoff/head_train_full --device cuda --batch-size 256
python export_train_logits.py --checkpoint models/kd_best.pt --output ~/runs/transformer_handoff/head_train_full_kd --device cuda --batch-size 256
cd ..
python -m qd.stop_scores --config configs/stop_score_study_transformer.yaml --save-raw
python -m qd.stop_scores --config configs/stop_score_study_transformer_kd.yaml --save-raw

# Mamba 3개: 예측 저장과 실험을 한 번에
bash scripts/run_stop_score_study_mamba.sh

# GRU 2개: 시점별 logits 저장부터 B0~B4까지
bash gru/gru_stop_score_study/scripts/run_study.sh --model both

# 입력 특징에 미래 시점이 섞이지 않는지 확인
python -m tests.test_stop_features
```

`--save-raw`를 붙이면 `<out_dir>/<name>/raw/`에 스케치별 원본 출력(분류 모델 logits, head 출력, head 가중치, AGC 검정 기록)이 저장된다. 파일 구성은 그 안의 `README.txt`에 있다. 같은 seed로 다시 실행하면 위 수치가 그대로 나오는 것을 확인했다.
