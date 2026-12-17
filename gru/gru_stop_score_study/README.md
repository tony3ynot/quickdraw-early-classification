# B0-B4 on the GRUs

Freezes the two trained GRUs (CE and Ranking), trains stop-score heads the same way as for the Transformer and Mamba models, and compares them with AGC. Per model: B1-B4 × 3 seeds = 12 heads.

| Condition | Target | Input | Score passed to AGC |
|---|---|---|---|
| B0 | none | current classifier output | max softmax |
| B1 | Correctness | 52 current features | q_C |
| B2 | Correctness | 63 current + history features | q_C |
| B3 | Harmful Risk | 52 current features | 1 − q_H |
| B4 | Harmful Risk | 63 current + history features | 1 − q_H |

Correctness: is the current prediction right. Harmful Risk: the full sketch would be classified correctly but stopping now gives a wrong answer. AGC uses α = 0.03, δ = 0.01, grid 0.001.

## Running

```bash
bash scripts/check_env.sh                          # check SciPy etc.
bash scripts/run_study.sh --model both --plan      # print paths only
bash scripts/run_study.sh --model baseline --smoke # whole pipeline on a small subset (results under smoke/)
bash scripts/run_study.sh --model both             # full study
bash scripts/run_online.sh --model baseline --seed 0   # optional: real batch-1 latency
python -m gru_stop.pack --results ~/runs/gru_stop_score_study/gru_baseline --output baseline_results.tar.gz
```

Order: check checkpoints and partitions → save per-checkpoint logits for train/valid/test → train heads → AGC calibration → test evaluation and report. The 1,400,000 train sketches are used only for head training; the 50,000 validation sketches are split by `data_splits/validation_partitions.npz` into head selection 10k / screening 20k / calibration 20k. If interrupted, the same command resumes.

## Inputs and outputs

| | Path |
|---|---|
| CE / Ranking checkpoints | `~/runs/gru2_20cls/best.pt`, `~/runs/gru2_20cls_rank_lam6/best.pt` (SHA-256 checked) |
| Configs | `configs/gru_backbone.yaml`, `configs/stop_score_gru_{baseline,ranking}.yaml` |
| Results | `~/runs/gru_stop_score_study/{gru_baseline,gru_ranking}/` (`results.json`, `summary.md`, heads, policies, per-sketch records) |

The results used in the paper are in `results/stop_score_study/gru_{baseline,ranking}/` at the repo root. Seeds for which AGC blocked stopping at some checkpoints are kept in the averages.
