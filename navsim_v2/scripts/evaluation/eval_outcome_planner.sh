#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OUTCOME_PLANNER_CHECKPOINT:?Set the complete selected OutcomePlanner checkpoint}"
export NAVSIM_DEVKIT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$NAVSIM_DEVKIT_ROOT/vjepa2${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "$NAVSIM_DEVKIT_ROOT"
python -u navsim/planning/script/run_pdm_score_sequential.py \
    train_test_split=navtest agent=drive_jepa_outcome_planner_agent \
    'agent.checkpoint_path=${oc.env:OUTCOME_PLANNER_CHECKPOINT}' \
    worker=single_machine_thread_pool worker.max_workers=8 worker.use_process_pool=false \
    metric_cache_path="${NAVSIM_EXP_ROOT}/Drive-JEPA-cache/metric_cache_v2" \
    experiment_name=eval_outcome_planner "$@"
