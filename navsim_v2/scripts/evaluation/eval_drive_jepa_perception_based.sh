#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../check_numpy_compat.sh"

export NAVSIM_DEVKIT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$NAVSIM_DEVKIT_ROOT/vjepa2${PYTHONPATH:+:$PYTHONPATH}"

CHECKPOINT="${NAVSIM_EXP_ROOT}/train_drive_jepa_perception_based_agent/2026.05.11.04.52.16/checkpoints/best_epoch18.ckpt"
# Or you can use the ckpt trained by yourself.

CACHE_PATH="${NAVSIM_EXP_ROOT}/Drive-JEPA-cache/metric_cache_v2"

TRAIN_TEST_SPLIT=navtest

python -u $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_sequential.py \
train_test_split=$TRAIN_TEST_SPLIT \
agent=drive_jepa_perception_based_agent \
agent.config.latent=False \
worker=single_machine_thread_pool \
worker.max_workers=16 \
worker.use_process_pool=false \
agent.checkpoint_path=$CHECKPOINT \
metric_cache_path=$CACHE_PATH \
experiment_name=eval_reproduce_drive_jepa_perception_based_agent_v2
