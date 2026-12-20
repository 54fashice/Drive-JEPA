#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 WANDB_MODE=offline
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/drive_jepa_inductor}"
# Deliberately load no planner/predictor checkpoint: merged encoder only.
bash "$SCRIPT_DIR/train_drive_jepa_perception_based.sh" \
    agent=drive_jepa_outcome_planner_agent experiment_name=outcome_planner \
    dataloader.params.batch_size=32 dataloader.params.num_workers=16 \
    dataloader.params.prefetch_factor=1 trainer.params.max_epochs=20 \
    trainer.params.gradient_clip_val=1.0 \
    cache_path="${NAVSIM_EXP_ROOT}/train_drive_jepa_perception_based_cache_v3_future4/" \
    seed=0 load_ckpt_path=null resume_ckpt_path=null "$@"
