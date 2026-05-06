#!/bin/bash

set -euo pipefail

if ! command -v python >/dev/null 2>&1; then
    echo "python is not on PATH. Activate the Drive-JEPA environment before running this script." >&2
    exit 1
fi

python - <<'PY'
try:
    import numpy as np
except Exception as exc:
    raise SystemExit(
        "Failed to import numpy in the active environment. "
        "Activate the Drive-JEPA environment first, then run `pip install -r requirements.txt` from the repo root if needed.\n"
        f"Original error: {exc}"
    )

version = np.__version__
major = int(version.split('.', 1)[0])
if major >= 2:
    raise SystemExit(
        "Detected NumPy "
        f"{version}, but this Drive-JEPA / nuPlan stack currently requires NumPy 1.x "
        "(the repo pins numpy==1.24.0 and opencv-python==4.9.0.80).\n"
        "Fix the active environment with:\n"
        "  pip install 'numpy==1.24.0'"
    )

try:
    import cv2
except Exception as exc:
    raise SystemExit(
        "OpenCV failed to import in the active environment. "
        "This usually means the OpenCV wheel was built against a different NumPy ABI.\n"
        "Try reinstalling the pinned stack with:\n"
        "  pip install 'numpy==1.24.0' 'opencv-python==4.9.0.80'\n"
        f"Original error: {exc}"
    )
PY