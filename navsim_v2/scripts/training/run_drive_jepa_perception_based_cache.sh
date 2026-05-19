#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/../check_numpy_compat.sh"

export NAVSIM_DEVKIT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$NAVSIM_DEVKIT_ROOT/vjepa2${PYTHONPATH:+:$PYTHONPATH}"

cd "$NAVSIM_DEVKIT_ROOT"

SRC_CACHE_PATH="${SRC_CACHE_PATH:-${NAVSIM_EXP_ROOT}/train_drive_jepa_perception_based_cache_v2}"
DST_CACHE_PATH="${DST_CACHE_PATH:-${NAVSIM_EXP_ROOT}/train_drive_jepa_perception_based_cache_v3_future4}"
NAVSIM_LOGS="${NAVSIM_LOGS:-${OPENSCENE_DATA_ROOT}/navsim_logs/trainval}"
SENSOR_BLOBS="${SENSOR_BLOBS:-${OPENSCENE_DATA_ROOT}/sensor_blobs/trainval}"
FUTURE_FRAMES="${FUTURE_FRAMES:-4}"
WORKERS="${WORKERS:-4}"

python scripts/training/patch_cache_future_sequence.py \
  --src-cache-path "$SRC_CACHE_PATH" \
  --dst-cache-path "$DST_CACHE_PATH" \
  --navsim-logs "$NAVSIM_LOGS" \
  --sensor-blobs "$SENSOR_BLOBS" \
  --future-frames "$FUTURE_FRAMES" \
  --workers "$WORKERS"
