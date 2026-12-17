# Transformer (CE / KD)

Code behind Section 3.2 (Transformer distillation and confidence), the Transformer rows of Table 2 and the Transformer costs in Table 5. Its training and evaluation code differs from the root `qd/`, so it lives here as a separate `qd` package. **Run every command from this folder (`transformer/`).**

## Contents

| Path | What it is |
|---|---|
| `qd/models/transformer.py` | 4-layer causal Transformer (d = 128, 4 heads, FFN 512, pre-LN, GELU, dropout 0.1, 796,436 parameters), with KV-cache inference |
| `qd/study.py` | The whole 2×2 study: CE training → teacher-logit cache → KD training → AGC calibration → test evaluation → report |
| `qd/study_train.py` | CE and KD training. KD loss is Eq. (1): `CE + 0.5·T²·KL(teacher_full ‖ student_prefix)`, T = 2 |
| `qd/study_evaluate.py` | Per-checkpoint predictions, Fixed 0.9 and AGC policies, recompute vs. KV-cache cost |
| `qd/agc.py` | Conditional AGC (Ringel et al., Algorithms 1-2). The root `qd/agc.py` uses this implementation unchanged |
| `configs/agc_kd_20cls.yaml` | Study config |
| `models/baseline_best.pt`, `models/kd_best.pt` | Trained weights (CE epoch 30, KD epoch 27). Only in the submission zip, not on GitHub |
| `load_transformer.py` | Loads the weights and classifies one sketch at the 10 checkpoints |
| `demo_stop.py`, `samples/` | Two real test sketches: prediction per checkpoint and where Fixed 0.9 / AGC stop |
| `export_train_logits.py` | Saves per-checkpoint logits of all 1,400,000 train sketches for training the stop-score heads |
| `scripts/verify_agc_reference.py` | Compares our AGC with the authors' public implementation |
| `tests/` | Unit tests: causality, KV-cache equivalence, KD loss, AGC |
| `AGC_KD_PROTOCOL.md` | Detailed record of the conditions (T0-T3), data partition and training setup |

## Running

```bash
# 1. Environment (L4 GPU, Python 3.10, PyTorch 2.8.0+cu128)
bash scripts/bootstrap_agc_kd.sh

# 2. Tests
python -m pytest tests -q

# 3. Full study (two training runs + evaluation, a few hours on one L4). Runs in the background without tmux
bash scripts/launch_agc_kd.sh
python scripts/study_status.py                     # progress
```

Results go to `~/runs/transformer4_agc_kd_v1/`. The results used in the paper are in `results/transformer/` at the repo root (`stopping_results.csv` holds T0-T3 for Tables 2 and 5).

To try the saved weights without training (CPU is fine):

```bash
python load_transformer.py --smoke-test
python load_transformer.py --checkpoint models/kd_best.pt --smoke-test
python load_transformer.py --input sketch.npy      # predictions for one stroke-3 [N,3] sketch
python demo_stop.py samples/bicycle.npy samples/umbrella.npy   # predictions + Fixed 0.9 / AGC stops
python demo_stop.py samples/bicycle.npy --checkpoint models/kd_best.pt
```

## Preprocessing (shared across the repo)

- Input is Sketch-RNN stroke-3 `(Δx, Δy, pen_lift)`. Only Δx and Δy are divided by the train standard deviation 50.841847462497554.
- Class order is the `classes` list in `configs/agc_kd_20cls.yaml` as written (not sorted). Checkpoints store the same order.
- At observation fraction f the model sees `max(1, ceil(N·f − 1e-9))` points.

The source files under `qd/`, `tests/`, `scripts/` and `configs/` are hashed into each run's protocol record. Their comments were translated to English after the paper's runs, so the hashes stored in `results/transformer/` match the earlier Korean-comment versions in git history, not the current files.
