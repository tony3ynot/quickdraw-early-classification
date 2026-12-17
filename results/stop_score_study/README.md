# Stop-score study (B0-B4) results

Raw numbers behind Sections 4-5 (Tables 3 and 4, Figs. 3-5). One folder per classifier.

| Folder | Classifier | Code |
|---|---|---|
| `transformer_baseline/` | Transformer CE | `qd/stop_scores.py` + `configs/stop_score_study_transformer.yaml` |
| `transformer_kd/` | Transformer KD | `qd/stop_scores.py` + `configs/stop_score_study_transformer_kd.yaml` |
| `mamba_baseline/` | Mamba CE | `qd/stop_scores.py` + `configs/stop_score_study_mamba_baseline.yaml` |
| `mamba_elects/` | Mamba ELECTS | `qd/stop_scores.py` + `configs/stop_score_study_mamba_elects.yaml` |
| `mamba_fixedweight/` | Mamba fixed-weight | `qd/stop_scores.py` + `configs/stop_score_study_mamba_fixedweight.yaml` |
| `gru_baseline/` | GRU CE | `gru/gru_stop_score_study/` (`configs/stop_score_gru_baseline.yaml`) |
| `gru_ranking/` | GRU Ranking | `gru/gru_stop_score_study/` (`configs/stop_score_gru_ranking.yaml`) |

Each `results.json` holds, for every condition (B0-B4) and seed (0, 1, 2), the AGC thresholds, test metrics (Stopping Accuracy, Mean Earliness, Harmful Gap, maximum accumulated Harmful Gap), AUROC and bootstrap intervals. `summary.md` is the same content as tables (in Korean).

## Turning them into the paper's numbers

Table 3 (mean ± sample standard deviation over three seeds), Table 4 and the numbers in Section 5 are computed by `analysis/analyze.py` from these `results.json` files and the raw GRU outputs.

```bash
python analysis/analyze.py outputs/gru_calibration_raw.tar.gz --results results --out analysis/out
```

`analysis/out/summary.csv` is Table 3 and `paired_means.csv` is Table 4. Seeds for which AGC blocked stopping at some checkpoints are kept in the averages.

## Rerunning

```bash
# Transformer: from transformer/, export train predictions for head training
cd transformer
python export_train_logits.py --output ~/runs/transformer_handoff/head_train_full --device cuda --batch-size 256
python export_train_logits.py --checkpoint models/kd_best.pt --output ~/runs/transformer_handoff/head_train_full_kd --device cuda --batch-size 256
cd ..
python -m qd.stop_scores --config configs/stop_score_study_transformer.yaml --save-raw
python -m qd.stop_scores --config configs/stop_score_study_transformer_kd.yaml --save-raw

# The three Mamba models: saves predictions and runs the study
bash scripts/run_stop_score_study_mamba.sh

# The two GRUs: from per-checkpoint logits through B0-B4
bash gru/gru_stop_score_study/scripts/run_study.sh --model both

# Check that no future observation leaks into the features
python -m tests.test_stop_features
```

With `--save-raw`, per-sketch raw outputs (classifier logits, head outputs, head weights, AGC test records) are written to `<out_dir>/<name>/raw/`; the `README.txt` there lists the files. Rerunning with the same seeds reproduces the numbers above.
