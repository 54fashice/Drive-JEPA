"""Incrementally add `camera_feature_future` to an existing pad_target.gz cache.

For each token in the cache directory it:
  1. finds the corresponding navsim_logs/<log_name>.pkl
  2. locates the token's frame inside the scene_dict_list
  3. reads the NEXT frame's CAM_F0 image (= t2 = the first future frame)
  4. crops 28-px borders, resizes to (512, 256), ToTensor -> float32
  5. merges into the cached target dict and writes back atomically

Idempotent: a token whose pad_target.gz already contains `camera_feature_future` is skipped.
Tokens with no future frame available (scene cut at end of log) are skipped and reported.

Multi-process: workers operate on disjoint log directories so no two processes touch the
same file. Use --workers to control parallelism.

Usage (inside docker):
    python navsim_v2/scripts/training/patch_cache_future_frame.py \
        --cache-path /workspace/Drive-JEPA/exp/train_drive_jepa_perception_based_cache_v2 \
        --navsim-logs /workspace/Drive-JEPA/dataset/navsim/navsim_logs/trainval \
        --sensor-blobs /workspace/Drive-JEPA/dataset/navsim/sensor_blobs/trainval \
        --workers 8
"""
import argparse
import gzip
import logging
import os
import pickle
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Crop / resize match drive_jepa_features.DriveJEPAFeatureBuilder._get_camera_feature.
CROP_TOP = 28
CROP_BOTTOM = -28
RESIZE_WH = (512, 256)
FUTURE_KEY = "camera_feature_future"
HAS_FUTURE_KEY = "has_future_frame"
# Shape used for both valid t2 images and zero-fill placeholders so the dataloader
# can collate samples with and without a future frame in the same batch.
FUTURE_TENSOR_SHAPE = (3, 256, 512)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("patch_cache_future_frame")


def _load_target(path: Path) -> Dict:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def _atomic_write_target(path: Path, data: Dict) -> None:
    """Write `data` to gzip-pickle at `path` atomically (write to tmp, then rename)."""
    with tempfile.NamedTemporaryFile(
        mode="wb", delete=False, dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    ) as raw_file:
        tmp_path = Path(raw_file.name)
        try:
            with gzip.GzipFile(fileobj=raw_file, mode="wb", compresslevel=1) as gz:
                pickle.dump(data, gz)
            raw_file.flush()
            os.fsync(raw_file.fileno())
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
    os.replace(tmp_path, path)


def _load_image_to_tensor(image_path: Path) -> torch.Tensor:
    """Read RGB image, crop top/bottom 28 px, resize to (512, 256), ToTensor [0,1] float32."""
    img = np.array(Image.open(image_path))
    img = img[CROP_TOP:CROP_BOTTOM]
    img = cv2.resize(img, RESIZE_WH)
    return transforms.ToTensor()(img)  # float32 [3, 256, 512]


def _build_token_index(scene_dict_list: List[Dict]) -> Dict[str, int]:
    return {frame["token"]: idx for idx, frame in enumerate(scene_dict_list)}


def _zero_future_tensor() -> torch.Tensor:
    """Placeholder tensor written when no t2 image is available. Marked by has_future_frame=0
    so the training-time L1 loss can mask it out."""
    return torch.zeros(FUTURE_TENSOR_SHAPE, dtype=torch.float32)


def _patch_one_log(
    log_name: str,
    log_dir: Path,
    log_pkl_path: Path,
    sensor_blobs_path: Path,
    overwrite: bool,
) -> Tuple[str, int, int, int, int, List[str]]:
    """Process every token cached under cache_path/<log_name>/.

    Returns (log_name, patched_with_future, patched_zero_filled, skipped_already_done,
             skipped_no_log_index, errors[]).
    """
    patched_real = 0
    patched_zero = 0
    skipped_already = 0
    skipped_no_index = 0
    errors: List[str] = []

    if not log_pkl_path.is_file():
        return log_name, 0, 0, 0, 0, [f"missing log pkl: {log_pkl_path}"]

    try:
        with open(log_pkl_path, "rb") as f:
            scene_dict_list = pickle.load(f)
    except Exception as exc:  # noqa: BLE001
        return log_name, 0, 0, 0, 0, [f"failed to load log pkl {log_pkl_path}: {exc}"]

    tok2idx = _build_token_index(scene_dict_list)

    for token_dir in log_dir.iterdir():
        if not token_dir.is_dir():
            continue
        tgt_path = token_dir / "pad_target.gz"
        if not tgt_path.is_file():
            continue

        token = token_dir.name
        try:
            tgt = _load_target(tgt_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{token}: load fail: {exc}")
            continue

        # Idempotent: a fully-patched target dict has BOTH camera_feature_future and
        # has_future_frame keys (regardless of whether t2 was found). Older patcher runs
        # may have written camera_feature_future without the mask -> upgrade those.
        if (not overwrite) and (FUTURE_KEY in tgt) and (HAS_FUTURE_KEY in tgt):
            skipped_already += 1
            continue

        idx = tok2idx.get(token)
        if idx is None:
            errors.append(f"{token}: not found in log pkl")
            tgt[FUTURE_KEY] = _zero_future_tensor()
            tgt[HAS_FUTURE_KEY] = torch.tensor(0, dtype=torch.uint8)
            try:
                _atomic_write_target(tgt_path, tgt)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{token}: write fail: {exc}")
                continue
            skipped_no_index += 1
            continue

        future_idx = idx + 1
        cam_future: Optional[torch.Tensor] = None
        fail_reason: Optional[str] = None
        if future_idx >= len(scene_dict_list):
            fail_reason = "no future frame (end of log)"
        else:
            future_frame = scene_dict_list[future_idx]
            cams = future_frame.get("cams", {})
            cam_f0 = cams.get("CAM_F0") or cams.get("cam_f0")
            if cam_f0 is None or "data_path" not in cam_f0:
                fail_reason = f"future frame {future_idx} has no CAM_F0 data_path"
            else:
                image_path = sensor_blobs_path / cam_f0["data_path"]
                if not image_path.is_file():
                    fail_reason = f"missing image {image_path}"
                else:
                    try:
                        cam_future = _load_image_to_tensor(image_path)
                    except Exception as exc:  # noqa: BLE001
                        fail_reason = f"image decode fail: {exc}"

        if cam_future is None:
            # Zero-fill with mask=0 so this sample still collates; training-time L1 loss
            # is masked out for these samples (it still contributes to BEV/scorer paths).
            tgt[FUTURE_KEY] = _zero_future_tensor()
            tgt[HAS_FUTURE_KEY] = torch.tensor(0, dtype=torch.uint8)
            try:
                _atomic_write_target(tgt_path, tgt)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{token}: write fail: {exc}")
                continue
            patched_zero += 1
            if fail_reason:
                errors.append(f"{token}: {fail_reason} (zero-filled)")
            continue

        tgt[FUTURE_KEY] = cam_future
        tgt[HAS_FUTURE_KEY] = torch.tensor(1, dtype=torch.uint8)
        try:
            _atomic_write_target(tgt_path, tgt)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{token}: write fail: {exc}")
            continue
        patched_real += 1

    return log_name, patched_real, patched_zero, skipped_already, skipped_no_index, errors


def _resolve_log_pkl(navsim_logs_root: Path, log_name: str) -> Path:
    """navsim_logs may be sharded across nested split dirs. Try direct, then recursive search."""
    direct = navsim_logs_root / f"{log_name}.pkl"
    if direct.is_file():
        return direct
    matches = list(navsim_logs_root.rglob(f"{log_name}.pkl"))
    if matches:
        return matches[0]
    return direct  # caller will treat as missing


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", required=True, type=Path)
    p.add_argument("--navsim-logs", required=True, type=Path,
                   help="Root containing <log_name>.pkl files (may be sharded into subdirs).")
    p.add_argument("--sensor-blobs", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true",
                   help="Re-extract camera_feature_future even if already present.")
    p.add_argument("--limit-logs", type=int, default=None,
                   help="Process only the first N log dirs (debug).")
    args = p.parse_args()

    if not args.cache_path.is_dir():
        logger.error("Cache path %s does not exist", args.cache_path)
        sys.exit(2)

    log_dirs = sorted([d for d in args.cache_path.iterdir() if d.is_dir()])
    if args.limit_logs is not None:
        log_dirs = log_dirs[: args.limit_logs]
    logger.info("Discovered %d log dirs under %s", len(log_dirs), args.cache_path)

    # Pre-resolve log pkl paths to fail-fast on missing logs.
    log_jobs = []
    missing = 0
    for log_dir in log_dirs:
        log_name = log_dir.name
        log_pkl = _resolve_log_pkl(args.navsim_logs, log_name)
        if not log_pkl.is_file():
            logger.warning("No pkl found for log %s under %s", log_name, args.navsim_logs)
            missing += 1
            continue
        log_jobs.append((log_name, log_dir, log_pkl))
    logger.info("Will process %d logs, %d missing pkl", len(log_jobs), missing)

    total_real = 0
    total_zero = 0
    total_already = 0
    total_no_index = 0
    error_log: List[str] = []

    def _accumulate(log_name, p_real, p_zero, a_n, ni_n, errs):
        nonlocal total_real, total_zero, total_already, total_no_index
        total_real += p_real
        total_zero += p_zero
        total_already += a_n
        total_no_index += ni_n
        error_log.extend(errs)
        logger.info("[%s] real=%d zero_filled=%d already=%d no_index=%d errors=%d",
                    log_name, p_real, p_zero, a_n, ni_n, len(errs))

    if args.workers <= 1:
        for log_name, log_dir, log_pkl in log_jobs:
            _, p_real, p_zero, a_n, ni_n, errs = _patch_one_log(
                log_name, log_dir, log_pkl, args.sensor_blobs, args.overwrite
            )
            _accumulate(log_name, p_real, p_zero, a_n, ni_n, errs)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut2name = {
                ex.submit(_patch_one_log, name, ld, lp, args.sensor_blobs, args.overwrite): name
                for name, ld, lp in log_jobs
            }
            for fut in as_completed(fut2name):
                log_name = fut2name[fut]
                try:
                    _, p_real, p_zero, a_n, ni_n, errs = fut.result()
                except Exception as exc:  # noqa: BLE001
                    logger.error("[%s] worker crashed: %s", log_name, exc)
                    error_log.append(f"{log_name}: worker exception: {exc}")
                    continue
                _accumulate(log_name, p_real, p_zero, a_n, ni_n, errs)

    logger.info(
        "DONE. real=%d zero_filled=%d already=%d no_index=%d errors=%d",
        total_real, total_zero, total_already, total_no_index, len(error_log),
    )
    if error_log:
        logger.warning("First 20 errors:\n  %s", "\n  ".join(error_log[:20]))
        if len(error_log) > 20:
            logger.warning("... and %d more", len(error_log) - 20)


if __name__ == "__main__":
    main()
