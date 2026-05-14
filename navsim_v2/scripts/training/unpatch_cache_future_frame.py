"""Remove the camera_feature_future / has_future_frame keys added by patch_cache_future_frame.py.

Useful if you want to revert the cache to its pre-patch state without re-running the full
caching pipeline. Atomic write per file; idempotent (a target file without the keys is skipped).

Usage:
    python navsim_v2/scripts/training/unpatch_cache_future_frame.py \
        --cache-path /workspace/Drive-JEPA/exp/train_drive_jepa_perception_based_cache_v2 \
        --workers 8
"""
import argparse
import gzip
import logging
import os
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

FUTURE_KEY = "camera_feature_future"
HAS_FUTURE_KEY = "has_future_frame"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("unpatch_cache_future_frame")


def _atomic_write(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(
        mode="wb", delete=False, dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    ) as raw_file:
        tmp = Path(raw_file.name)
        try:
            with gzip.GzipFile(fileobj=raw_file, mode="wb", compresslevel=1) as gz:
                pickle.dump(data, gz)
            raw_file.flush()
            os.fsync(raw_file.fileno())
        except Exception:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
    os.replace(tmp, path)


def _unpatch_one_log(log_dir: Path) -> Tuple[str, int, int, List[str]]:
    removed = 0
    untouched = 0
    errs: List[str] = []
    for token_dir in log_dir.iterdir():
        if not token_dir.is_dir():
            continue
        p = token_dir / "pad_target.gz"
        if not p.is_file():
            continue
        try:
            with gzip.open(p, "rb") as f:
                d = pickle.load(f)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{token_dir.name}: load fail: {exc}")
            continue
        modified = False
        if FUTURE_KEY in d:
            d.pop(FUTURE_KEY)
            modified = True
        if HAS_FUTURE_KEY in d:
            d.pop(HAS_FUTURE_KEY)
            modified = True
        if not modified:
            untouched += 1
            continue
        try:
            _atomic_write(p, d)
        except Exception as exc:  # noqa: BLE001
            errs.append(f"{token_dir.name}: write fail: {exc}")
            continue
        removed += 1
    return log_dir.name, removed, untouched, errs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-path", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    log_dirs = sorted([d for d in args.cache_path.iterdir() if d.is_dir()])
    logger.info("Found %d log dirs", len(log_dirs))

    total_removed = 0
    total_untouched = 0
    all_errs: List[str] = []
    if args.workers <= 1:
        for ld in log_dirs:
            name, r, u, errs = _unpatch_one_log(ld)
            total_removed += r
            total_untouched += u
            all_errs.extend(errs)
            logger.info("[%s] removed=%d untouched=%d errors=%d", name, r, u, len(errs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut2name = {ex.submit(_unpatch_one_log, ld): ld.name for ld in log_dirs}
            for fut in as_completed(fut2name):
                name = fut2name[fut]
                try:
                    _, r, u, errs = fut.result()
                except Exception as exc:  # noqa: BLE001
                    all_errs.append(f"{name}: worker exception: {exc}")
                    continue
                total_removed += r
                total_untouched += u
                all_errs.extend(errs)
                logger.info("[%s] removed=%d untouched=%d errors=%d", name, r, u, len(errs))

    logger.info("DONE. removed=%d untouched=%d errors=%d",
                total_removed, total_untouched, len(all_errs))
    if all_errs:
        logger.warning("First 20 errors:\n  %s", "\n  ".join(all_errs[:20]))


if __name__ == "__main__":
    main()
