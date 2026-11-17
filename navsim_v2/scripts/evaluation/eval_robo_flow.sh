#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${ROBO_FLOW_CHECKPOINT:?Set ROBO_FLOW_CHECKPOINT to the complete selected checkpoint}"
bash "$SCRIPT_DIR/../check_numpy_compat.sh"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/drive_jepa_inductor}"
export NAVSIM_DEVKIT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$NAVSIM_DEVKIT_ROOT/vjepa2${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
cd "$NAVSIM_DEVKIT_ROOT"
python -u navsim/planning/script/run_pdm_score_sequential.py \
    train_test_split=navtest agent=drive_jepa_robo_flow_agent \
    'agent.checkpoint_path=${oc.env:ROBO_FLOW_CHECKPOINT}' \
    worker=single_machine_thread_pool worker.max_workers=8 worker.use_process_pool=false \
    metric_cache_path="${NAVSIM_EXP_ROOT}/Drive-JEPA-cache/metric_cache_v2" \
    experiment_name=eval_robo_flow "$@"
