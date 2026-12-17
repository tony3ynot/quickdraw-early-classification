# GRU ranking loss, ECEC

Two additions on top of the GRU in `gru_baseline/`:

- **Ranking loss** (Eq. 3 in the paper): `CE + λ·ranking`, λ = 6. At each point it penalizes the true-class margin for dropping below the largest margin seen so far. Gradients are stopped through the past maximum only; BPTT through the GRU is left intact. The model is trained from scratch (seed 0, 30 epochs), not fine-tuned from the baseline.
- **ECEC** (Eq. 4): the classifier stays frozen. Past predictions are fused into a stop score using per-checkpoint confusion tables estimated on validation. No network is trained.

| File | What it is |
|---|---|
| `qd_exp/ranking_loss.py` | Ranking loss (PyTorch version + NumPy reference used in tests) |
| `qd_exp/train_ranking.py` | Ranking training |
| `qd_exp/ecec.py` | Confusion-table estimation, ECEC scores, threshold selection |
| `qd_exp/workflow.py` | Whole pipeline: collect predictions → fix policies → test evaluation → report |
| `qd_exp/online.py` | Latency measured by actually running batch-1 inference (`recompute` / `stream_chunk`) |
| `qd_gru/` | Same model and data code as `gru_baseline/` |

## Running

```bash
bash scripts/run_ranking.sh --plan          # print paths and settings only
bash scripts/smoke_ranking.sh               # unit tests + 20 training steps + evaluation on a small subset
bash scripts/run_ranking.sh                 # train Ranking, compare with CE → ~/runs/gru2_20cls_ranking_compare
bash scripts/smoke_ecec.sh
bash scripts/run_ecec.sh                    # ECEC on the CE model → ~/runs/gru2_20cls_ecec
bash scripts/run_ranking_with_ecec.sh       # CE/Ranking × Fixed 0.9/ECEC, four conditions
bash scripts/run_ranking_sweep.sh           # optional: choose λ ∈ {1, 3, 6} on validation
```

`comparison.md` in the result folder is the summary. `python -m qd_exp.report --result <folder>/comparison.json` rebuilds the report without a GPU.

## How the ECEC policy is fixed

The 50,000 validation sketches are split 40/40/20 per class: fit (20,000) for the confusion tables, tune (20,000) for the threshold, audit (10,000) for a final check. The threshold minimizes `0.8·(1 − stopping accuracy) + 0.2·mean observation fraction`. The "validation-matched fixed" control is the earliest-stopping fixed softmax threshold whose validation accuracy is at least ECEC's. Everything is fixed before looking at test. Equations and differences from the original paper are in `METHODS.md`.
