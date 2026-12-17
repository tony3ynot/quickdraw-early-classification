# Learning When to Stop

Code for our final project in *Fundamentals of Deep Learning* (SNU). Team: Seojin Lee, Yewon Son, Juyong Park, Seongwook Jeong.

The task is to classify a QuickDraw sketch before it is finished. We compare stop scores that decide when the current prediction can be committed. The seven classifiers (GRU ×2, Mamba ×3, Transformer ×2) are kept frozen. On top of each we train a small MLP that predicts either "is the current prediction correct?" or "would stopping now be harmful?", set per-checkpoint thresholds with AGC, and compare the result with max softmax.

## Quick run

Takes about a minute on a CPU. Nothing is trained; it only uses the saved weights and outputs.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt pytest
bash scripts/demo.sh
```

The demo checks that the stop-score features never look at future observations, runs the Transformer tests, classifies two real test sketches at every checkpoint and shows where Fixed 0.9 and AGC stop, and finally recomputes the numbers in Tables 3, 4 and 5(a) of the paper.

## Layout

```text
qd/            shared code (data, AGC, stop scores B0-B4) and the Mamba models
transformer/   Transformer CE / KD; run from inside this folder
gru/           GRU CE / Ranking, ECEC, and B0-B4 for the GRUs; three subprojects, each run from inside its folder
analysis/      recomputes the numbers in Sections 5-6 from saved outputs
configs/       Mamba training configs and stop-score study configs
data_splits/   partition of the 50,000 validation sketches (head selection 10k / screening 20k / calibration 20k)
scripts/       environment setup and run scripts
results/       raw results reported in the paper
```

The submission zip also contains files that are not on GitHub:

- `transformer/models/`, `checkpoints/mamba/`, `checkpoints/gru/`: checkpoints of the seven classifiers
- `checkpoints/stop_heads/`: the 84 stop-score heads (7 models × B1-B4 × 3 seeds)
- `outputs/`: per-checkpoint logits, head outputs and AGC records saved during the stop-score study

## Environment and data

Training and evaluation ran on one L4 GPU, Ubuntu 22.04, Python 3.10, PyTorch 2.8.0.

```bash
bash scripts/setup_env.sh                      # Mamba, GRU, stop-score study (~/venvs/qd)
bash transformer/scripts/bootstrap_agc_kd.sh   # Transformer (~/venvs/qd-transformer)
python -m qd.data --config configs/mamba_20cls.yaml   # download the data and build the cache
```

We use the official [Sketch-RNN QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset#sketch-rnn-quickdraw-dataset) files with their original split: 70,000 / 2,500 / 2,500 sketches per class for train / valid / test.

## Running everything from scratch

### Classifiers (Section 3, Table 2)

```bash
# Mamba: CE, ELECTS, fixed-weight. About 3 hours each on an L4
bash scripts/run_baseline.sh configs/mamba_20cls.yaml
python -m qd.dump --config configs/mamba_20cls.yaml
bash scripts/run_elects.sh && bash scripts/post_elects.sh
bash scripts/run_baseline.sh configs/mamba_20cls_fixedstop.yaml
python -m qd.dump --config configs/mamba_20cls_fixedstop.yaml

# Transformer: trains CE and KD, then evaluates Fixed 0.9 / AGC
cd transformer && bash scripts/launch_agc_kd.sh && cd ..

# GRU: CE, ECEC, Ranking, Ranking + ECEC
bash gru/gru_baseline/scripts/run_baseline.sh configs/gru_20cls.yaml
bash gru/gru_extensions_src/scripts/run_ecec.sh
bash gru/gru_extensions_src/scripts/run_ranking.sh
bash gru/gru_extensions_src/scripts/run_ranking_with_ecec.sh
```

To skip training, copy the checkpoints to `~/runs/<run_name>/best.pt` (`cp -r checkpoints/mamba/* checkpoints/gru/* ~/runs/`).

### Stop scores B0-B4 (Sections 4-5, Table 3)

The classifiers stay frozen; only the heads are trained, on the saved per-checkpoint logits. About 5 minutes per model.

```bash
bash scripts/run_stop_score_study_mamba.sh
python -m qd.stop_scores --config configs/stop_score_study_transformer.yaml --save-raw
python -m qd.stop_scores --config configs/stop_score_study_transformer_kd.yaml --save-raw
bash gru/gru_stop_score_study/scripts/run_study.sh --model both
```

For the Transformer, first create the train logits for head training with `transformer/export_train_logits.py` (see [results/stop_score_study/README.md](results/stop_score_study/README.md)).

### Paper numbers (Sections 5-6)

```bash
python analysis/analyze.py outputs/gru_calibration_raw.tar.gz --results results --out analysis/out
```

`summary.csv` is Table 3, `paired_means.csv` is Table 4, and `high_scores.csv` and `calibration.csv` hold the values in Figs. 4 and 5.

## Paper sections and code

| Paper | Code |
|---|---|
| 3.2 Transformer KD | `transformer/qd/study_train.py` |
| 3.3 Mamba ELECTS, DOS | `qd/train.py`, `qd/optimal_stopping.py` |
| 3.4 GRU ranking loss, ECEC | `gru/gru_extensions_src/qd_exp/ranking_loss.py`, `ecec.py` |
| 4 Stop-score heads and features | `qd/stop_scores.py` |
| 4.3 AGC | `qd/agc.py` (checked against the public implementation of Ringel et al.: `transformer/scripts/verify_agc_reference.py`) |
| 6 Cost measurement | `qd/evaluate.py`, `transformer/qd/study_evaluate.py`, `gru/gru_extensions_src/qd_exp/online.py` |

Code comments were translated from Korean to English after the experiments; the code itself is unchanged. Log messages, generated reports (`results/**/*.md`) and the detailed method notes (`gru/*/METHODS.md`, `transformer/AGC_KD_PROTOCOL.md`, `results/mamba_algorithms.md`) are still in Korean.
