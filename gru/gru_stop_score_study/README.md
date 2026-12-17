# GRU에서 B0~B4

학습이 끝난 GRU 두 개(CE, Ranking)를 고정하고, Transformer·Mamba와 같은 방식으로 정지 점수 head를 학습해 AGC로 비교한다. 모델마다 B1~B4 × seed 3 = head 12개.

| 조건 | 학습 목표 | 입력 | AGC에 넣는 점수 |
|---|---|---|---|
| B0 | 없음 | 현재 분류 출력 | max softmax |
| B1 | Correctness | 현재 특징 52개 | q_C |
| B2 | Correctness | 현재 + 이력 63개 | q_C |
| B3 | Harmful Risk | 현재 특징 52개 | 1 − q_H |
| B4 | Harmful Risk | 현재 + 이력 63개 | 1 − q_H |

Correctness는 현재 예측이 맞았는지, Harmful Risk는 끝까지 보면 맞히는데 지금 멈추면 틀리는지다. AGC는 α = 0.03, δ = 0.01, grid 0.001.

## 실행

```bash
bash scripts/check_env.sh                          # SciPy 등 확인
bash scripts/run_study.sh --model both --plan      # 경로만 출력
bash scripts/run_study.sh --model baseline --smoke # 작은 표본으로 전체 흐름 점검 (결과는 smoke/ 아래)
bash scripts/run_study.sh --model both             # 본 실험
bash scripts/run_online.sh --model baseline --seed 0   # 선택: batch 1 실제 latency
python -m gru_stop.pack --results ~/runs/gru_stop_score_study/gru_baseline --output baseline_results.tar.gz
```

순서는 체크포인트·분할 확인 → train/valid/test 시점별 logits 저장 → head 학습 → AGC 보정 → test 평가와 보고서다. train 1,400,000개는 head 학습에만 쓰고, valid 50,000개는 `data_splits/validation_partitions.npz`대로 head 선택 10k / screening 20k / calibration 20k로 나눈다. 중간에 끊기면 같은 명령으로 이어서 돈다.

## 입력과 출력

| | 경로 |
|---|---|
| CE / Ranking 체크포인트 | `~/runs/gru2_20cls/best.pt`, `~/runs/gru2_20cls_rank_lam6/best.pt` (SHA-256 확인) |
| 설정 | `configs/gru_backbone.yaml`, `configs/stop_score_gru_{baseline,ranking}.yaml` |
| 결과 | `~/runs/gru_stop_score_study/{gru_baseline,gru_ranking}/` (`results.json`, `summary.md`, head, 정책, 스케치별 기록) |

논문에 쓴 결과는 레포 루트 `results/stop_score_study/gru_{baseline,ranking}/`에 있다. AGC가 일부 시점에서 정지를 막은 seed도 평균에서 빼지 않는다.
