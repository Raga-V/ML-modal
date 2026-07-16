"""
Generate Dataset Splits — Train / Val / Test

Creates stratified train/val/test split text files from a patch manifest.
From the reference paper: validation uses stratified sampling (100 samples).

Usage:
    python scripts/generate_splits.py \\
        --manifest data/processed/cband/patch_manifest.json \\
        --splits_dir data/splits \\
        --prefix cband \\
        --val_ratio 0.15 \\
        --test_ratio 0.10 \\
        --seed 42
"""

import os
import json
import random
import argparse
import logging
from typing import List

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def generate_splits(
    manifest_path: str,
    splits_dir: str,
    prefix: str = "cband",
    val_ratio: float = 0.15,
    test_ratio: float = 0.10,
    seed: int = 42,
    val_samples: int = None,
) -> None:
    """
    Generate train/val/test splits from a patch manifest.

    Args:
        manifest_path: JSON manifest from dataset_builder.py
        splits_dir: Directory to write split text files
        prefix: Prefix for output files (cband or sband)
        val_ratio: Fraction for validation
        test_ratio: Fraction for test
        seed: Random seed for reproducibility
        val_samples: If set, fixed number of validation samples (paper: 100)
    """
    os.makedirs(splits_dir, exist_ok=True)
    random.seed(seed)

    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    # Get all patch IDs
    all_ids = [
        os.path.splitext(os.path.basename(e["image"]))[0]
        for e in manifest
    ]

    # Separate patches with and without water for stratification
    water_ids = []
    no_water_ids = []

    for entry in manifest:
        patch_id = os.path.splitext(os.path.basename(entry["image"]))[0]
        mask_path = entry.get("mask")
        has_water = False

        if mask_path and os.path.exists(str(mask_path)):
            from osgeo import gdal
            raster = gdal.Open(mask_path, gdal.GA_ReadOnly)
            if raster:
                arr = raster.GetRasterBand(1).ReadAsArray()
                raster = None
                has_water = (arr == 1).any()

        if has_water:
            water_ids.append(patch_id)
        else:
            no_water_ids.append(patch_id)

    logger.info(f"Total patches: {len(all_ids)} (water: {len(water_ids)}, no-water: {len(no_water_ids)})")

    random.shuffle(water_ids)
    random.shuffle(no_water_ids)

    # Stratified split
    def split_list(lst: List[str], val_r: float, test_r: float):
        n = len(lst)
        n_test = int(n * test_r)
        n_val = int(n * val_r)
        n_train = n - n_test - n_val
        return lst[:n_train], lst[n_train:n_train + n_val], lst[n_train + n_val:]

    water_train, water_val, water_test = split_list(water_ids, val_ratio, test_ratio)
    nw_train, nw_val, nw_test = split_list(no_water_ids, val_ratio, test_ratio)

    train_ids = water_train + nw_train
    val_ids = water_val + nw_val
    test_ids = water_test + nw_test

    # Apply fixed val sample count (paper: 100 validation samples)
    if val_samples is not None:
        # Keep stratified ratio in fixed samples
        water_count = min(val_samples // 2, len(water_val))
        nw_count = min(val_samples - water_count, len(nw_val))
        val_ids = water_val[:water_count] + nw_val[:nw_count]
        random.shuffle(val_ids)
        logger.info(f"Validation fixed to {len(val_ids)} samples (paper: 100)")

    random.shuffle(train_ids)
    random.shuffle(val_ids)
    random.shuffle(test_ids)

    # Write split files
    for split_name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        out_path = os.path.join(splits_dir, f"{prefix}_{split_name}.txt")
        with open(out_path, "w") as f:
            f.write("\n".join(ids))
        logger.info(f"  {split_name}: {len(ids)} patches → {out_path}")

    # Write stats
    stats = {
        "total": len(all_ids),
        "train": len(train_ids),
        "val": len(val_ids),
        "test": len(test_ids),
        "water_total": len(water_ids),
        "no_water_total": len(no_water_ids),
    }
    with open(os.path.join(splits_dir, f"{prefix}_split_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Split stats: {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dataset train/val/test splits")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--splits_dir", type=str, default="data/splits")
    parser.add_argument("--prefix", type=str, default="cband", choices=["cband", "sband"])
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_samples", type=int, default=None,
                        help="Fix val to N samples (paper uses 100)")
    args = parser.parse_args()

    generate_splits(
        manifest_path=args.manifest,
        splits_dir=args.splits_dir,
        prefix=args.prefix,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        val_samples=args.val_samples,
    )
