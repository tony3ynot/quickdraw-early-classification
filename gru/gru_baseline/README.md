# GRU baseline

Trains a 2-layer GRU with CE and evaluates it with Fixed 0.9. Data and preprocessing share the Mamba cache (`~/data/quickdraw/cache`); results go to `~/runs/gru2_20cls`.

```bash
python -m qd_gru.data --config configs/gru_20cls.yaml   # check sample counts (1,400,000 / 50,000 / 50,000)
bash scripts/smoke.sh                                    # unit tests + 20 training steps + evaluation on 32 test sketches
bash scripts/run_baseline.sh                             # 30 epochs, then test evaluation; resumes from last.pt if interrupted
python -m qd_gru.evaluate --config configs/gru_20cls.yaml   # rerun evaluation only
```

## Setup

| Item | Value |
|---|---|
| Model | Linear(3→256) → unidirectional 2-layer GRU (hidden 256) → LayerNorm → Linear(256→20), 796,180 parameters |
| Input | stroke-3 `(Δx, Δy, pen_lift)`, Δx and Δy divided by the train standard deviation, at most 200 points |
| Loss | CE averaged over all non-padding points |
| Training | 30 epochs, batch 512, AdamW (lr 1e-3, wd 0.05), 1,000 warmup steps then cosine, grad clip 1.0, BF16 |
| Best epoch | highest mean validation accuracy over the 10%-100% checkpoints |
| Evaluation | 50,000 test sketches, batch 1, FP32 |

## Evaluation

At observation fraction f the model sees the first `max(1, ceil(N·f))` points and stops at the first checkpoint where the max softmax reaches 0.9 (or at 100%). The same policy is actually run in two ways to measure cost:

- `recompute`: process the whole prefix from scratch at every checkpoint
- `stream_chunk`: keep the hidden state and process only the new points

FLOPs count matrix multiply-accumulates (1 MAC = 1 FLOP). One pass over a prefix of length T costs `787,200·T + 5,120` (input projection, GRU matrix products, classification head on the last point). Latency is measured with `time.perf_counter` after GPU synchronization, excluding data loading and 100 warmup sketches.
