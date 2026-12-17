# GRU (CE / Ranking)

논문 3.4절(GRU margin ranking, ECEC), Table 2의 GRU 행, Table 3의 GRU 두 행, 5.6절, Table 5의 GRU 비용을 만든 코드가 들어갈 자리다.

## 들어 있는 것

- `STOP_SCORE_METHODS.md`: GRU에 B0~B4를 적용한 방법. 특징·head·AGC 설정은 레포 루트의 `qd/stop_scores.py`, `qd/agc.py`, `data_splits/validation_partitions.npz`를 바이트 단위로 그대로 썼다.
- 결과: `results/stop_score_study/gru_baseline/`, `results/stop_score_study/gru_ranking/`

## 아직 넣어야 하는 것

- [ ] GRU 분류 모델 (`Linear(3→256) → GRU 2층 hidden 256 → LayerNorm → Linear(256→20)`, 796,180개)
- [ ] CE 학습, margin ranking loss(λ = 6) 학습
- [ ] ECEC 적합과 threshold 선택, tuned fixed threshold
- [ ] 관찰 시점별 예측 저장 (`predictions/<model>/<split>/logits.npy` 등)
- [ ] B0~B4 실행 어댑터 (`resolved_config.yaml`의 `adapter` 항목)
- [ ] MACs 계산과 batch 1 latency 측정 (Table 5)
- [ ] GRU 체크포인트 2개 (CE epoch 18, Ranking epoch 22)
