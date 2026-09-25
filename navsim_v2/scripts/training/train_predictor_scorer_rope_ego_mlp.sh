#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/train_drive_jepa_perception_based.sh" \
    experiment_name=ego_rollout_experiments/predictor_scorer_rope_ego_mlp_b64_w16_pf1 \
    agent.config.use_predictor=true \
    agent.config.use_predictor_features=true \
    agent.config.use_scorer_future=true \
    dataloader.params.batch_size=32 \
    dataloader.params.num_workers=16 \
    dataloader.params.prefetch_factor=1 \
    trainer.params.max_epochs=20 \
    cache_path="${NAVSIM_EXP_ROOT}/train_drive_jepa_perception_based_cache_v3_future4/" \
    seed=0 load_ckpt_path=null resume_ckpt_path=null \
    "$@"
