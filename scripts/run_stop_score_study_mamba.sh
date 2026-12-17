#!/usr/bin/env bash
# Run the stop-score study (B0-B4) on the three Mamba models.
#   1) save logits for the full train split of each model (for training the stop-score heads)
#   2) save valid/test predictions if missing
#   3) run the B0-B4 comparison
# Classifiers are not retrained. About 5 minutes per model.
#
#   bash scripts/run_stop_score_study_mamba.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source ~/venvs/qd/bin/activate

run_one() {  # args: model config, run name, study config
  local model_config=$1 run_name=$2 study_config=$3
  [ -f ~/runs/"$run_name"/obs_train_logits.npz ] || python -m qd.dump --config "$model_config" --splits train --logits-only
  [ -f ~/runs/"$run_name"/obs_valid.npz ] || python -m qd.dump --config "$model_config"
  python -m qd.stop_scores --config "$study_config"
}

run_one configs/mamba_20cls.yaml           mamba2_20cls           configs/stop_score_study_mamba_baseline.yaml
run_one configs/mamba_20cls_elects.yaml    mamba2_20cls_elects    configs/stop_score_study_mamba_elects.yaml
run_one configs/mamba_20cls_fixedstop.yaml mamba2_20cls_fixedstop configs/stop_score_study_mamba_fixedweight.yaml
