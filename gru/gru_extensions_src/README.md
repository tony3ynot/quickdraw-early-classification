# GRU Ranking loss, ECEC

`gru_baseline/`과 같은 GRU 구조에 두 가지를 더한다.

- **Ranking loss** (논문 식 3): `CE + λ·ranking`, λ = 6. 각 점에서 정답 클래스 margin이 그 전 시점까지의 최대 margin보다 작아지면 벌점을 준다. 과거 최대값 쪽은 gradient를 끊지만 GRU의 BPTT는 그대로 둔다. baseline 가중치에서 이어 학습하지 않고 seed 0에서 새로 30 epoch 학습한다.
- **ECEC** (식 4): 분류 모델은 고정하고, validation에서 구한 시점별 혼동 표로 지난 예측들을 합쳐 정지 점수를 만든다. 신경망 학습은 없다.

| 파일 | 내용 |
|---|---|
| `qd_exp/ranking_loss.py` | ranking loss (PyTorch 구현 + 검증용 NumPy 구현) |
| `qd_exp/train_ranking.py` | Ranking 학습 |
| `qd_exp/ecec.py` | 혼동 표 추정, ECEC 점수, threshold 선택 |
| `qd_exp/workflow.py` | 예측 수집 → 정책 결정 → test 평가 → 보고서 전체 흐름 |
| `qd_exp/online.py` | batch 1 실제 실행으로 latency 측정 (`recompute` / `stream_chunk`) |
| `qd_gru/` | `gru_baseline/`과 같은 모델·데이터 코드 |

## 실행

```bash
bash scripts/run_ranking.sh --plan          # 경로와 설정만 출력
bash scripts/smoke_ranking.sh               # 단위 테스트 + 20 step 학습 + 작은 표본 평가
bash scripts/run_ranking.sh                 # Ranking 학습 후 CE와 비교 → ~/runs/gru2_20cls_ranking_compare
bash scripts/smoke_ecec.sh
bash scripts/run_ecec.sh                    # CE 모델에 ECEC → ~/runs/gru2_20cls_ecec
bash scripts/run_ranking_with_ecec.sh       # CE/Ranking × Fixed 0.9/ECEC 네 조건
bash scripts/run_ranking_sweep.sh           # 선택: λ ∈ {1, 3, 6}을 validation으로 비교
```

결과 폴더의 `comparison.md`가 요약이고, `python -m qd_exp.report --result <폴더>/comparison.json`으로 GPU 없이 보고서만 다시 만들 수 있다.

## ECEC 정책 정하는 법

validation 50,000개를 클래스별로 40/40/20으로 나눈다: fit 20,000개로 혼동 표, tune 20,000개로 threshold, audit 10,000개로 확인. threshold는 `0.8·(1 − 정지 정확도) + 0.2·평균 관찰 비율`이 가장 작은 값을 고른다. 비교용 "validation-matched fixed"는 ECEC와 validation 정확도가 같거나 높은 고정 threshold 중 가장 이르게 멈추는 것이다. 모두 test를 보기 전에 정한다. 자세한 수식과 원 논문과의 차이는 `METHODS.md`.
