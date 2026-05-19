"""Create a new Drive-JEPA cache with multi-frame future targets.

This script upgrades an existing cache without modifying it.  It copies or
hard-links cached files from ``src_cache_path`` into ``dst_cache_path`` and
rewrites only ``pad_target.gz`` with additional keys:

  - camera_feature_future_seq: [K, 3, 256, 512]
  - has_future_frame_seq: [K]
  - future_ego_status_seq: [K, 11]
  - has_future_ego_status_seq: [K]

The old single-step keys ``camera_feature_future`` and ``has_future_frame`` are
kept for backward compatibility.
"""

import argparse
import gzip
import logging
import math
import os
import pickle
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from pyquaternion import Quaternion
from torchvision import transforms

CROP_TOP = 28
CROP_BOTTOM = -28
RESIZE_WH = (512, 256)
FUTURE_KEY = "camera_feature_future"
HAS_FUTURE_KEY = "has_future_frame"
FUTURE_SEQ_KEY = "camera_feature_future_seq"
HAS_FUTURE_SEQ_KEY = "has_future_frame_seq"
FUTURE_EGO_SEQ_KEY = "future_ego_status_seq"
HAS_FUTURE_EGO_SEQ_KEY = "has_future_ego_status_seq"
TARGET_FILE = "pad_target.gz"
FUTURE_TENSOR_SHAPE = (3, 256, 512)
EGO_STATUS_DIM = 11

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("patch_cache_future_sequence")


def _load_target(path: Path) -> Dict:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def _atomic_write_target(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    img = np.array(Image.open(image_path))
    img = img[CROP_TOP:CROP_BOTTOM]
    img = cv2.resize(img, RESIZE_WH)
    return transforms.ToTensor()(img)


def _zero_future_tensor() -> torch.Tensor:
    return torch.zeros(FUTURE_TENSOR_SHAPE, dtype=torch.float32)


def _zero_ego_status() -> torch.Tensor:
    return torch.zeros((EGO_STATUS_DIM,), dtype=torch.float32)


def _yaw_from_frame(frame: Dict) -> float:
    return float(Quaternion(*frame["ego2global_rotation"]).yaw_pitch_roll[0])


def _global_pose_from_frame(frame: Dict) -> np.ndarray:
    translation = frame["ego2global_translation"]
    return np.array([translation[0], translation[1], _yaw_from_frame(frame)], dtype=np.float64)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _relative_pose(origin_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    dx = target_pose[0] - origin_pose[0]
    dy = target_pose[1] - origin_pose[1]
    yaw0 = origin_pose[2]
    cos_yaw = math.cos(-yaw0)
    sin_yaw = math.sin(-yaw0)
    return np.array(
        [
            cos_yaw * dx - sin_yaw * dy,
            sin_yaw * dx + cos_yaw * dy,
            _wrap_angle(float(target_pose[2] - yaw0)),
        ],
        dtype=np.float32,
    )


def _ego_status_to_tensor(current_frame: Dict, future_frame: Dict) -> torch.Tensor:
    origin_pose = _global_pose_from_frame(current_frame)
    target_pose = _global_pose_from_frame(future_frame)
    local_pose = torch.tensor(_relative_pose(origin_pose, target_pose), dtype=torch.float32)
    ego_dynamic_state = future_frame["ego_dynamic_state"]
    velocity = torch.tensor(ego_dynamic_state[:2], dtype=torch.float32)
    acceleration = torch.tensor(ego_dynamic_state[2:], dtype=torch.float32)
    driving_command = torch.tensor(future_frame["driving_command"], dtype=torch.float32)
    return torch.cat([local_pose, velocity, acceleration, driving_command], dim=-1)


def _build_token_index(scene_dict_list: List[Dict]) -> Dict[str, int]:
    return {frame["token"]: idx for idx, frame in enumerate(scene_dict_list)}


def _resolve_log_pkl(navsim_logs_root: Path, log_name: str) -> Path:
    direct = navsim_logs_root / f"{log_name}.pkl"
    if direct.is_file():
        return direct
    matches = list(navsim_logs_root.rglob(f"{log_name}.pkl"))
    if matches:
        return matches[0]
    return direct


def _link_or_copy_file(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists():
        if not overwrite:
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _link_or_copy_for_copytree(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _mirror_non_target_files(src_token_dir: Path, dst_token_dir: Path, overwrite: bool) -> None:
    dst_token_dir.mkdir(parents=True, exist_ok=True)
    for child in src_token_dir.iterdir():
        if child.name == TARGET_FILE:
            continue
        dst_child = dst_token_dir / child.name
        if child.is_file():
            _link_or_copy_file(child, dst_child, overwrite)
        elif child.is_dir():
            if dst_child.exists() and overwrite:
                shutil.rmtree(dst_child)
            if not dst_child.exists():
                shutil.copytree(child, dst_child, copy_function=_link_or_copy_for_copytree)


def _existing_future_frame(tgt: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    future = tgt.get(FUTURE_KEY)
    valid = tgt.get(HAS_FUTURE_KEY)
    if isinstance(future, torch.Tensor) and future.shape == FUTURE_TENSOR_SHAPE:
        if isinstance(valid, torch.Tensor):
            return future, valid.to(torch.uint8).reshape(())
        return future, torch.tensor(1, dtype=torch.uint8)
    return _zero_future_tensor(), torch.tensor(0, dtype=torch.uint8)


def _extract_future_sequence(
    tgt: Dict,
    scene_dict_list: List[Dict],
    token_idx: int,
    sensor_blobs_path: Path,
    future_frames: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    future_tensors: List[torch.Tensor] = []
    future_masks: List[torch.Tensor] = []
    ego_tensors: List[torch.Tensor] = []
    ego_masks: List[torch.Tensor] = []
    errors: List[str] = []

    current_frame = scene_dict_list[token_idx]
    cached_first_future, cached_first_valid = _existing_future_frame(tgt)

    for step in range(future_frames):
        frame_idx = token_idx + step + 1
        future_tensor = _zero_future_tensor()
        has_future = torch.tensor(0, dtype=torch.uint8)
        future_ego = _zero_ego_status()
        has_future_ego = torch.tensor(0, dtype=torch.uint8)

        if step == 0 and cached_first_valid.item() > 0:
            future_tensor = cached_first_future
            has_future = cached_first_valid

        if frame_idx >= len(scene_dict_list):
            errors.append(f"future step {step}: no frame at index {frame_idx}")
        else:
            future_frame = scene_dict_list[frame_idx]
            try:
                future_ego = _ego_status_to_tensor(current_frame, future_frame)
                has_future_ego = torch.tensor(1, dtype=torch.uint8)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"future step {step}: ego decode fail: {exc}")

            if has_future.item() == 0:
                cams = future_frame.get("cams", {})
                cam_f0 = cams.get("CAM_F0") or cams.get("cam_f0")
                if cam_f0 is None or "data_path" not in cam_f0:
                    errors.append(f"future step {step}: no CAM_F0 data_path")
                else:
                    image_path = sensor_blobs_path / cam_f0["data_path"]
                    if not image_path.is_file():
                        errors.append(f"future step {step}: missing image {image_path}")
                    else:
                        try:
                            future_tensor = _load_image_to_tensor(image_path)
                            has_future = torch.tensor(1, dtype=torch.uint8)
                        except Exception as exc:  # noqa: BLE001
                            errors.append(f"future step {step}: image decode fail: {exc}")

        future_tensors.append(future_tensor)
        future_masks.append(has_future)
        ego_tensors.append(future_ego)
        ego_masks.append(has_future_ego)

    return (
        torch.stack(future_tensors, dim=0),
        torch.stack(future_masks, dim=0),
        torch.stack(ego_tensors, dim=0),
        torch.stack(ego_masks, dim=0),
        errors,
    )


def _target_has_sequence(tgt: Dict, future_frames: int) -> bool:
    seq = tgt.get(FUTURE_SEQ_KEY)
    mask = tgt.get(HAS_FUTURE_SEQ_KEY)
    ego_seq = tgt.get(FUTURE_EGO_SEQ_KEY)
    ego_mask = tgt.get(HAS_FUTURE_EGO_SEQ_KEY)
    return (
        isinstance(seq, torch.Tensor)
        and tuple(seq.shape) == (future_frames, *FUTURE_TENSOR_SHAPE)
        and isinstance(mask, torch.Tensor)
        and tuple(mask.shape) == (future_frames,)
        and isinstance(ego_seq, torch.Tensor)
        and tuple(ego_seq.shape) == (future_frames, EGO_STATUS_DIM)
        and isinstance(ego_mask, torch.Tensor)
        and tuple(ego_mask.shape) == (future_frames,)
    )


def _patch_one_log(
    log_name: str,
    src_log_dir: Path,
    dst_log_dir: Path,
    log_pkl_path: Path,
    sensor_blobs_path: Path,
    future_frames: int,
    overwrite: bool,
) -> Tuple[str, int, int, int, int, List[str]]:
    patched = 0
    skipped_already = 0
    skipped_no_index = 0
    errors_count = 0
    errors: List[str] = []

    if not log_pkl_path.is_file():
        return log_name, 0, 0, 0, 1, [f"missing log pkl: {log_pkl_path}"]

    try:
        with open(log_pkl_path, "rb") as f:
            scene_dict_list = pickle.load(f)
    except Exception as exc:  # noqa: BLE001
        return log_name, 0, 0, 0, 1, [f"failed to load log pkl {log_pkl_path}: {exc}"]

    tok2idx = _build_token_index(scene_dict_list)

    for src_token_dir in src_log_dir.iterdir():
        if not src_token_dir.is_dir():
            continue
        token = src_token_dir.name
        dst_token_dir = dst_log_dir / token
        src_tgt_path = src_token_dir / TARGET_FILE
        dst_tgt_path = dst_token_dir / TARGET_FILE

        if not src_tgt_path.is_file():
            continue

        try:
            _mirror_non_target_files(src_token_dir, dst_token_dir, overwrite=overwrite)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{token}: mirror non-target files fail: {exc}")
            errors_count += 1
            continue

        try:
            if dst_tgt_path.is_file() and not overwrite:
                dst_tgt = _load_target(dst_tgt_path)
                if _target_has_sequence(dst_tgt, future_frames):
                    skipped_already += 1
                    continue
        except Exception:
            pass

        try:
            tgt = _load_target(src_tgt_path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{token}: load target fail: {exc}")
            errors_count += 1
            continue

        idx = tok2idx.get(token)
        if idx is None:
            tgt[FUTURE_SEQ_KEY] = torch.zeros((future_frames, *FUTURE_TENSOR_SHAPE), dtype=torch.float32)
            tgt[HAS_FUTURE_SEQ_KEY] = torch.zeros((future_frames,), dtype=torch.uint8)
            tgt[FUTURE_EGO_SEQ_KEY] = torch.zeros((future_frames, EGO_STATUS_DIM), dtype=torch.float32)
            tgt[HAS_FUTURE_EGO_SEQ_KEY] = torch.zeros((future_frames,), dtype=torch.uint8)
            skipped_no_index += 1
            errors.append(f"{token}: not found in log pkl")
        else:
            seq, mask, ego_seq, ego_mask, seq_errors = _extract_future_sequence(
                tgt, scene_dict_list, idx, sensor_blobs_path, future_frames
            )
            tgt[FUTURE_SEQ_KEY] = seq
            tgt[HAS_FUTURE_SEQ_KEY] = mask
            tgt[FUTURE_EGO_SEQ_KEY] = ego_seq
            tgt[HAS_FUTURE_EGO_SEQ_KEY] = ego_mask
            if seq_errors:
                errors.extend(f"{token}: {err}" for err in seq_errors)

        # Keep the current one-step training path compatible.
        tgt[FUTURE_KEY] = tgt[FUTURE_SEQ_KEY][0]
        tgt[HAS_FUTURE_KEY] = tgt[HAS_FUTURE_SEQ_KEY][0]

        try:
            _atomic_write_target(dst_tgt_path, tgt)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{token}: write target fail: {exc}")
            errors_count += 1
            continue
        patched += 1

    return log_name, patched, skipped_already, skipped_no_index, errors_count, errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-cache-path", required=True, type=Path)
    parser.add_argument("--dst-cache-path", required=True, type=Path)
    parser.add_argument("--navsim-logs", required=True, type=Path)
    parser.add_argument("--sensor-blobs", required=True, type=Path)
    parser.add_argument("--future-frames", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-logs", type=int, default=None)
    args = parser.parse_args()

    if not args.src_cache_path.is_dir():
        logger.error("Source cache path %s does not exist", args.src_cache_path)
        sys.exit(2)
    if args.future_frames < 1:
        logger.error("--future-frames must be >= 1")
        sys.exit(2)

    args.dst_cache_path.mkdir(parents=True, exist_ok=True)
    log_dirs = sorted([d for d in args.src_cache_path.iterdir() if d.is_dir()])
    if args.limit_logs is not None:
        log_dirs = log_dirs[: args.limit_logs]

    jobs = []
    missing = 0
    for src_log_dir in log_dirs:
        log_name = src_log_dir.name
        log_pkl = _resolve_log_pkl(args.navsim_logs, log_name)
        if not log_pkl.is_file():
            logger.warning("No pkl found for log %s under %s", log_name, args.navsim_logs)
            missing += 1
            continue
        jobs.append((log_name, src_log_dir, args.dst_cache_path / log_name, log_pkl))

    logger.info(
        "Upgrading %d logs from %s to %s with future_frames=%d (%d missing pkl)",
        len(jobs),
        args.src_cache_path,
        args.dst_cache_path,
        args.future_frames,
        missing,
    )

    total_patched = 0
    total_already = 0
    total_no_index = 0
    total_error_count = 0
    error_log: List[str] = []

    def accumulate(log_name: str, patched: int, already: int, no_index: int, error_count: int, errs: List[str]) -> None:
        nonlocal total_patched, total_already, total_no_index, total_error_count
        total_patched += patched
        total_already += already
        total_no_index += no_index
        total_error_count += error_count
        error_log.extend(errs)
        logger.info(
            "[%s] patched=%d already=%d no_index=%d hard_errors=%d warnings=%d",
            log_name,
            patched,
            already,
            no_index,
            error_count,
            len(errs),
        )

    if args.workers <= 1:
        for job in jobs:
            result = _patch_one_log(*job, args.sensor_blobs, args.future_frames, args.overwrite)
            accumulate(*result)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_name = {
                executor.submit(
                    _patch_one_log,
                    name,
                    src_log_dir,
                    dst_log_dir,
                    log_pkl,
                    args.sensor_blobs,
                    args.future_frames,
                    args.overwrite,
                ): name
                for name, src_log_dir, dst_log_dir, log_pkl in jobs
            }
            for future in as_completed(future_to_name):
                log_name = future_to_name[future]
                try:
                    accumulate(*future.result())
                except Exception as exc:  # noqa: BLE001
                    total_error_count += 1
                    error_log.append(f"{log_name}: worker crash: {exc}")
                    logger.exception("Worker failed for log %s", log_name)

    logger.info(
        "Done. patched=%d already=%d no_index=%d hard_errors=%d warnings=%d",
        total_patched,
        total_already,
        total_no_index,
        total_error_count,
        len(error_log),
    )
    if error_log:
        error_path = args.dst_cache_path / "future_sequence_patch_warnings.txt"
        error_path.write_text("\n".join(error_log[:200000]))
        logger.info("Wrote warnings to %s", error_path)


if __name__ == "__main__":
    main()