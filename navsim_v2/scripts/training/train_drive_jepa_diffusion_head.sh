#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../check_numpy_compat.sh"

export NAVSIM_DEVKIT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DRIVE_JEPA_ROOT="$(cd "$NAVSIM_DEVKIT_ROOT/.." && pwd)"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$NAVSIM_DEVKIT_ROOT/vjepa2${PYTHONPATH:+:$PYTHONPATH}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

TRAIN_TEST_SPLIT=navtrain

# Anchor-guided trajectory diffusion head experiment.
# Keeps the original V-JEPA image encoder, Bev_refiner and PDM scorer, but
# replaces MLP proposal generation with anchor denoising.
torchrun --standalone --nproc_per_node=gpu "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
        agent=drive_jepa_diffusion_head_agent \
        dataloader.params.batch_size=32 \
        dataloader.params.num_workers=32 \
        experiment_name=train_drive_jepa_diffusion_head_agent \
        train_test_split=$TRAIN_TEST_SPLIT \
        trainer.params.max_epochs=20 \
        trainer.params.strategy=ddp_find_unused_parameters_true \
        cache_path="${NAVSIM_EXP_ROOT}/train_drive_jepa_perception_based_cache_v2/" \
        use_cache_without_dataset=True \
        force_cache_computation=False \
        "$@"
