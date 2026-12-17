# GRU baseline

2-layer GRU를 CE로 학습하고 Fixed 0.9로 평가한다. 데이터와 전처리는 Mamba와 같은 캐시(`~/data/quickdraw/cache`)를 쓰고, 결과는 `~/runs/gru2_20cls`에 저장된다.

```bash
python -m qd_gru.data --config configs/gru_20cls.yaml   # 데이터 개수 확인 (1,400,000 / 50,000 / 50,000)
bash scripts/smoke.sh                                    # 단위 테스트 + 20 step 학습 + test 32개 평가
bash scripts/run_baseline.sh                             # 30 epoch 학습 후 test 평가. 끊기면 last.pt에서 이어서
python -m qd_gru.evaluate --config configs/gru_20cls.yaml   # 평가만 다시
```

## 설정

| 항목 | 값 |
|---|---|
| 모델 | Linear(3→256) → 단방향 GRU 2층 (hidden 256) → LayerNorm → Linear(256→20), 796,180개 |
| 입력 | stroke-3 `(Δx, Δy, pen_lift)`, Δx·Δy를 train 표준편차로 나눔, 최대 200점 |
| Loss | 패딩이 아닌 모든 점의 CE 평균 |
| 학습 | 30 epoch, batch 512, AdamW (lr 1e-3, wd 0.05), warmup 1,000 step 후 cosine, grad clip 1.0, BF16 |
| best 선택 | validation에서 10%~100% 관찰 시점 정확도 평균이 가장 높은 epoch |
| 평가 | test 50,000개, batch 1, FP32 |

## 평가 방식

관찰 시점 f에서 앞의 `max(1, ceil(N·f))`개 점을 보고, max softmax가 처음 0.9 이상인 시점에 멈춘다 (끝까지 안 되면 100%). 같은 정책을 두 방식으로 실제 실행해서 비용을 잰다.

- `recompute`: 시점마다 prefix 전체를 처음부터 다시 처리
- `stream_chunk`: hidden state를 유지하고 새로 들어온 점만 처리

FLOPs는 MAC 1회 = 1 FLOP으로 센 행렬 연산량이다. 길이 T prefix 한 번의 비용은 `787,200·T + 5,120` (입력 projection, GRU 행렬곱, 마지막 점의 분류 head). latency는 GPU 동기화 후 `time.perf_counter`로 재며, 데이터 로딩과 warmup 100개는 뺀다.
