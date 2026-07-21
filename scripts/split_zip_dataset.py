"""
split_zip_dataset.py
=====================
Extracts SAR dataset ZIP files and produces stratified Train / Val / Test splits.

See scripts/instructions.md for full usage guide.
Run with --help for all options.
"""

import os
import sys
import json
import math
import shutil
import random
import zipfile
import hashlib
import logging
import argparse
import platform
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import List, Tuple, Dict, Optional

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs("logs", exist_ok=True)
log_file = os.path.join("logs", "split_zip_dataset.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

IS_WINDOWS = platform.system() == "Windows"


# ──────────────────────────────────────────────────────────────────────────────
# ZIP Utilities
# ──────────────────────────────────────────────────────────────────────────────

def list_zip_contents(zip_path: str) -> Dict:
    """
    Inspect a ZIP file and return structural metadata.

    Returns dict with:
        top_level_dirs  — list of top-level directory names
        top_level_files — list of top-level file names
        total_files     — total number of member files
        total_size_mb   — uncompressed total size in MB
        has_images_dir  — True if 'images/' sub-directory detected (patch layout)
        has_masks_dir   — True if 'masks/' sub-directory detected
    """
    top_dirs = set()
    top_files = []
    total_size = 0
    has_images_dir = False
    has_masks_dir = False

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            total_size += info.file_size

            if len(parts) == 1:
                if info.is_dir():
                    top_dirs.add(parts[0].rstrip("/"))
                else:
                    top_files.append(parts[0])
            elif len(parts) >= 2:
                top_dirs.add(parts[0])
                if parts[0].lower() in ("images", "image"):
                    has_images_dir = True
                if parts[0].lower() in ("masks", "mask", "labels", "label"):
                    has_masks_dir = True

        total_files = len([m for m in zf.infolist() if not m.is_dir()])

    return {
        "top_level_dirs":  sorted(top_dirs),
        "top_level_files": top_files,
        "total_files":     total_files,
        "total_size_mb":   total_size / (1024 ** 2),
        "has_images_dir":  has_images_dir,
        "has_masks_dir":   has_masks_dir,
    }


def detect_layout(zip_info: Dict) -> str:
    """
    Guess the ZIP layout type.

    Returns:
        'patch'  — images/ + masks/ directories → patch-level split
        'scene'  — top-level scene sub-directories → scene-level split
        'flat'   — top-level TIF files (single scene) → wrapped as one scene
    """
    if zip_info["has_images_dir"]:
        return "patch"
    if zip_info["top_level_dirs"]:
        return "scene"
    if any(f.lower().endswith(".tif") for f in zip_info["top_level_files"]):
        return "flat"
    return "scene"


def extract_zip(
    zip_path: str,
    extract_dir: str,
    dry_run: bool = False,
    skip_existing: bool = True,
) -> str:
    """
    Extract a ZIP file to extract_dir/<zip_stem>/.

    Args:
        zip_path:     Path to .zip file
        extract_dir:  Parent directory for extraction
        dry_run:      If True, only log — don't extract
        skip_existing: Skip if already extracted

    Returns:
        Path to the extracted sub-directory
    """
    stem = Path(zip_path).stem
    dest = os.path.join(extract_dir, stem)

    if skip_existing and os.path.isdir(dest) and os.listdir(dest):
        logger.info(f"  [skip] Already extracted: {dest}")
        return dest

    if dry_run:
        logger.info(f"  [dry-run] Would extract {zip_path} → {dest}")
        return dest

    os.makedirs(dest, exist_ok=True)
    logger.info(f"  Extracting {os.path.basename(zip_path)} → {dest}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total = len(members)
        for i, member in enumerate(members, 1):
            zf.extract(member, dest)
            if i % 200 == 0 or i == total:
                pct = 100 * i / total
                print(f"    {i}/{total} files extracted ({pct:.0f}%)", end="\r")
    print()

    logger.info(f"  Done: {dest}")
    return dest


# ──────────────────────────────────────────────────────────────────────────────
# Scene Discovery
# ──────────────────────────────────────────────────────────────────────────────

def discover_scenes(
    extracted_dir: str,
    masks_subdir: str = "masks",
) -> List[Dict]:
    """
    Walk an extracted directory and find all SAR scenes.

    A "scene" is any subdirectory that contains at least one .tif file.
    Returns list of dicts: {id, path, mask_path (or None)}
    """
    scenes = []
    root = Path(extracted_dir)

    # Check if root itself is a scene (flat layout)
    tifs_in_root = list(root.glob("*.tif"))
    if tifs_in_root and not any(c.is_dir() for c in root.iterdir()):
        scenes.append({
            "id":        root.name,
            "path":      str(root),
            "mask_path": None,
        })
        return scenes

    # Find mask directory (may be at root level)
    masks_dir = root / masks_subdir
    mask_lookup: Dict[str, str] = {}
    if masks_dir.is_dir():
        for mf in masks_dir.glob("*.tif"):
            # Key: scene ID prefix of the mask filename
            key = mf.stem.replace("_mask", "").replace("_water", "").lower()
            mask_lookup[key] = str(mf)

    # Walk top-level subdirectories
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if child.name.lower() in (masks_subdir.lower(), "masks", "mask", "labels"):
            continue

        # Check the subdirectory has some TIF content (direct or nested)
        tifs = list(child.rglob("*.tif"))
        if not tifs:
            continue

        # Look up matching mask
        scene_key = child.name.lower()
        mask_path = mask_lookup.get(scene_key)
        if mask_path is None:
            # Fuzzy match: check if any mask filename contains this scene id
            for k, v in mask_lookup.items():
                if scene_key in k or k in scene_key:
                    mask_path = v
                    break

        scenes.append({
            "id":        child.name,
            "path":      str(child),
            "mask_path": mask_path,
        })

    logger.info(f"  Discovered {len(scenes)} scenes in {extracted_dir}")
    return scenes


def discover_patches(
    extracted_dir: str,
    images_subdir: str = "images",
    masks_subdir: str = "masks",
) -> List[Dict]:
    """
    Walk an extracted directory for pre-extracted patch TIFFs.

    Returns list of dicts: {id, image_path, mask_path (or None)}
    """
    root = Path(extracted_dir)
    images_dir = root / images_subdir
    masks_dir  = root / masks_subdir

    if not images_dir.is_dir():
        # Fallback: look for TIFs directly in root
        images_dir = root

    image_files = sorted(images_dir.glob("*.tif"))
    if not image_files:
        image_files = sorted(images_dir.rglob("*.tif"))

    # Build mask lookup by stem
    mask_lookup: Dict[str, str] = {}
    if masks_dir.is_dir():
        for mf in masks_dir.glob("*.tif"):
            mask_lookup[mf.stem] = str(mf)

    patches = []
    for img_path in image_files:
        stem = img_path.stem
        mask_path = mask_lookup.get(stem)
        patches.append({
            "id":         stem,
            "image_path": str(img_path),
            "mask_path":  mask_path,
        })

    logger.info(f"  Discovered {len(patches)} patches in {extracted_dir}")
    return patches


# ──────────────────────────────────────────────────────────────────────────────
# Water Content Check (for stratification)
# ──────────────────────────────────────────────────────────────────────────────

def has_water(mask_path: Optional[str]) -> bool:
    """
    Return True if the mask TIF contains any water pixels (value == 1).
    Falls back to False if mask is unavailable or GDAL not installed.
    """
    if not mask_path or not os.path.exists(mask_path):
        return False
    try:
        from osgeo import gdal
        gdal.UseExceptions()
        raster = gdal.Open(mask_path, gdal.GA_ReadOnly)
        if raster is None:
            return False
        arr = raster.GetRasterBand(1).ReadAsArray()
        raster = None
        return bool((arr == 1).any())
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Splitting Logic
# ──────────────────────────────────────────────────────────────────────────────

def stratified_split(
    items: List[Dict],
    train_r: float,
    val_r: float,
    test_r: float,
    seed: int,
    stratify: bool = False,
    id_key: str = "id",
    mask_key: str = "mask_path",
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Split a list of items into train / val / test.

    When stratify=True, items are grouped by whether they contain water,
    and each group is split independently to preserve class ratio.

    Args:
        items:    List of item dicts
        train_r:  Training fraction
        val_r:    Validation fraction
        test_r:   Test fraction  (should be 1 - train_r - val_r)
        seed:     Random seed
        stratify: Split within water/non-water groups separately
        id_key:   Key for item ID in the dict
        mask_key: Key for mask path in the dict

    Returns:
        (train_list, val_list, test_list)
    """
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6, (
        f"Ratios must sum to 1.0 — got {train_r + val_r + test_r:.4f}"
    )

    rng = random.Random(seed)

    def _split_one_group(group: List[Dict]) -> Tuple[List, List, List]:
        shuffled = group[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, round(n * train_r)) if n >= 3 else n
        n_val   = max(0, round(n * val_r))   if n >= 3 else 0
        n_train = min(n_train, n - n_val)
        n_test  = n - n_train - n_val
        return (
            shuffled[:n_train],
            shuffled[n_train:n_train + n_val],
            shuffled[n_train + n_val:],
        )

    if stratify:
        logger.info("  Stratifying by water content (inspecting masks)…")
        water_group    = [it for it in items if has_water(it.get(mask_key))]
        no_water_group = [it for it in items if not has_water(it.get(mask_key))]

        logger.info(
            f"  Water scenes/patches: {len(water_group)}  |  "
            f"No-water: {len(no_water_group)}"
        )

        w_tr, w_va, w_te    = _split_one_group(water_group)
        nw_tr, nw_va, nw_te = _split_one_group(no_water_group)

        train = w_tr + nw_tr
        val   = w_va + nw_va
        test  = w_te + nw_te
    else:
        train, val, test = _split_one_group(items)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test


# ──────────────────────────────────────────────────────────────────────────────
# File Operations
# ──────────────────────────────────────────────────────────────────────────────

def place_item(
    src_path: str,
    dest_dir: str,
    copy: bool,
    dry_run: bool,
) -> str:
    """
    Copy or symlink src_path into dest_dir.

    Returns the destination path.
    """
    name = os.path.basename(src_path.rstrip("/\\"))
    dest = os.path.join(dest_dir, name)

    if dry_run:
        action = "copy" if copy else "symlink"
        logger.debug(f"    [dry-run] {action}: {src_path} → {dest}")
        return dest

    if os.path.exists(dest) or os.path.islink(dest):
        return dest  # Already placed

    if copy:
        if os.path.isdir(src_path):
            shutil.copytree(src_path, dest)
        else:
            shutil.copy2(src_path, dest)
    else:
        os.symlink(os.path.abspath(src_path), dest)

    return dest


# ──────────────────────────────────────────────────────────────────────────────
# Save Split Artefacts
# ──────────────────────────────────────────────────────────────────────────────

def save_splits(
    train: List[Dict],
    val:   List[Dict],
    test:  List[Dict],
    splits_dir: str,
    prefix: str,
    id_key: str = "id",
    dry_run: bool = False,
) -> None:
    """
    Write .txt split files and JSON manifest + stats to splits_dir.
    """
    os.makedirs(splits_dir, exist_ok=True)

    def _write_txt(name: str, items: List[Dict]) -> None:
        path = os.path.join(splits_dir, f"{prefix}_{name}.txt")
        if not dry_run:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(it[id_key] for it in items))
        logger.info(f"  Wrote {len(items):>5} IDs → {path}")

    _write_txt("train", train)
    _write_txt("val",   val)
    _write_txt("test",  test)

    # Stats
    stats = {
        "prefix":      prefix,
        "timestamp":   datetime.utcnow().isoformat() + "Z",
        "total":       len(train) + len(val) + len(test),
        "train":       len(train),
        "val":         len(val),
        "test":        len(test),
        "train_pct":   round(100 * len(train) / max(len(train) + len(val) + len(test), 1), 1),
        "val_pct":     round(100 * len(val)   / max(len(train) + len(val) + len(test), 1), 1),
        "test_pct":    round(100 * len(test)  / max(len(train) + len(val) + len(test), 1), 1),
    }
    stats_path = os.path.join(splits_dir, f"{prefix}_split_stats.json")
    if not dry_run:
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

    # Full manifest: maps each item ID to its split
    manifest = {}
    for split_name, items in [("train", train), ("val", val), ("test", test)]:
        for it in items:
            entry = dict(it)
            entry["split"] = split_name
            manifest[it[id_key]] = entry

    manifest_path = os.path.join(splits_dir, f"{prefix}_split_manifest.json")
    if not dry_run:
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    return stats


# ──────────────────────────────────────────────────────────────────────────────
# ASCII Summary Table
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(
    stats: Dict,
    zip_files: List[str],
    output_dir: str,
    splits_dir: str,
    mode: str,
    dry_run: bool,
) -> None:
    w = 62
    sep = "─" * w

    def row(label, value):
        print(f"│  {label:<28}{value:<28}│")

    print(f"\n╔{'═' * w}╗")
    tag = " [DRY RUN]" if dry_run else ""
    print(f"│{'  ZIP Dataset Split Complete' + tag:^{w}}│")
    print(f"╠{sep}╣")
    row("Mode",             mode)
    row("Sensor / prefix",  stats["prefix"])
    row("ZIP file(s)",      str(len(zip_files)))
    row("Total items",      str(stats["total"]))
    print(f"╠{sep}╣")
    row("Train",  f"{stats['train']:>5}  ({stats['train_pct']}%)")
    row("Val",    f"{stats['val']:>5}  ({stats['val_pct']}%)")
    row("Test",   f"{stats['test']:>5}  ({stats['test_pct']}%)")
    print(f"╠{sep}╣")
    row("Output dir",   output_dir)
    row("Split files",  splits_dir)
    row("Log",          log_file)
    print(f"╚{'═' * w}╝\n")

    print("  Next steps:")
    p = stats["prefix"]
    print(f"  1. Run preprocessing:")
    print(f"       python preprocessing/dataset_builder.py \\")
    print(f"           --sensor {p}  --input {output_dir}/train \\")
    print(f"           --output data/processed/{p}")
    print(f"  2. Train teacher:")
    print(f"       python training/train_teacher.py --config configs/teacher_cband.yaml")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="split_zip_dataset.py",
        description="Extract SAR ZIP datasets and split into Train/Val/Test.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See scripts/instructions.md for full documentation.",
    )

    # Input
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--zip",     type=str,
                     help="Path to a single .zip dataset file")
    src.add_argument("--zip_dir", type=str,
                     help="Directory containing multiple .zip files")

    # Output
    p.add_argument("--output",      type=str, required=True,
                   help="Root output dir (train/val/test subfolders created here)")
    p.add_argument("--splits_dir",  type=str, default="data/splits",
                   help="Directory for .txt split files  (default: data/splits)")
    p.add_argument("--extract_dir", type=str, default=None,
                   help="Temp extraction dir (default: <output>/.extracted)")

    # Sensor / mode
    p.add_argument("--sensor", type=str, default="cband",
                   choices=["cband", "sband"],
                   help="Sensor type used as file prefix  (default: cband)")
    p.add_argument("--mode",   type=str, default="scene",
                   choices=["scene", "patch"],
                   help="Split at scene or patch level  (default: scene)")

    # Ratios
    p.add_argument("--train_ratio", type=float, default=0.70,
                   help="Training fraction  (default: 0.70)")
    p.add_argument("--val_ratio",   type=float, default=0.15,
                   help="Validation fraction  (default: 0.15)")
    p.add_argument("--test_ratio",  type=float, default=None,
                   help="Test fraction  (default: 1 - train - val)")

    # Options
    p.add_argument("--seed",          type=int,  default=42)
    p.add_argument("--stratify",      action="store_true",
                   help="Stratify split by water content (needs masks)")
    p.add_argument("--copy",          action="store_true",
                   help="Copy files instead of symlinks (auto-enabled on Windows)")
    p.add_argument("--no_extract",    action="store_true",
                   help="Skip extraction (assume already done)")
    p.add_argument("--dry_run",       action="store_true",
                   help="Show plan without modifying disk")
    p.add_argument("--masks_subdir",  type=str, default="masks",
                   help="Sub-directory name for masks inside ZIP  (default: masks)")
    p.add_argument("--images_subdir", type=str, default="images",
                   help="Sub-directory name for images inside ZIP (patch mode, default: images)")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── Resolve ratios ─────────────────────────────────────────────────────
    train_r = args.train_ratio
    val_r   = args.val_ratio
    test_r  = args.test_ratio if args.test_ratio is not None else round(1.0 - train_r - val_r, 8)

    if abs(train_r + val_r + test_r - 1.0) > 1e-5:
        logger.error(
            f"Ratios must sum to 1.0  (got {train_r + val_r + test_r:.4f}). "
            "Adjust --train_ratio / --val_ratio / --test_ratio."
        )
        sys.exit(1)

    # Force copy on Windows (symlinks require elevated privileges)
    use_copy = args.copy or IS_WINDOWS

    # ── Collect ZIP files ─────────────────────────────────────────────────
    if args.zip:
        zip_files = [args.zip]
    else:
        zip_dir = Path(args.zip_dir)
        zip_files = sorted(zip_dir.glob("*.zip"))
        if not zip_files:
            logger.error(f"No .zip files found in: {args.zip_dir}")
            sys.exit(1)
        zip_files = [str(z) for z in zip_files]

    logger.info(f"{'=' * 62}")
    logger.info(f"  split_zip_dataset.py  —  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'=' * 62}")
    logger.info(f"  ZIP files  : {len(zip_files)}")
    logger.info(f"  Mode       : {args.mode}")
    logger.info(f"  Sensor     : {args.sensor}")
    logger.info(f"  Ratios     : train={train_r:.0%}  val={val_r:.0%}  test={test_r:.0%}")
    logger.info(f"  Seed       : {args.seed}")
    logger.info(f"  Copy mode  : {use_copy}")
    logger.info(f"  Dry run    : {args.dry_run}")

    # ── Extraction directory ───────────────────────────────────────────────
    extract_dir = args.extract_dir or os.path.join(args.output, ".extracted")
    os.makedirs(extract_dir, exist_ok=True)

    # ── Create output split dirs ───────────────────────────────────────────
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(args.output, split), exist_ok=True)

    # ── Process each ZIP ───────────────────────────────────────────────────
    all_items: List[Dict] = []

    for zip_path in zip_files:
        logger.info(f"\nProcessing: {os.path.basename(zip_path)}")

        # Inspect ZIP
        zip_info = list_zip_contents(zip_path)
        detected_layout = detect_layout(zip_info)
        effective_mode = args.mode if args.mode else detected_layout

        logger.info(
            f"  Detected layout: {detected_layout}  |  "
            f"Files: {zip_info['total_files']}  |  "
            f"Size: {zip_info['total_size_mb']:.1f} MB"
        )

        # Extract
        if not args.no_extract:
            extracted = extract_zip(zip_path, extract_dir, dry_run=args.dry_run)
        else:
            extracted = os.path.join(extract_dir, Path(zip_path).stem)
            logger.info(f"  --no_extract: assuming {extracted}")

        # Discover items
        if effective_mode == "patch":
            items = discover_patches(
                extracted,
                images_subdir=args.images_subdir,
                masks_subdir=args.masks_subdir,
            )
        else:
            items = discover_scenes(
                extracted,
                masks_subdir=args.masks_subdir,
            )

        # Tag each item with its source ZIP
        for it in items:
            it["source_zip"] = os.path.basename(zip_path)

        all_items.extend(items)

    if not all_items:
        logger.error("No scenes or patches discovered! Check ZIP layout and --mode setting.")
        sys.exit(1)

    logger.info(f"\nTotal items across all ZIPs: {len(all_items)}")

    # ── Split ──────────────────────────────────────────────────────────────
    id_key   = "id"
    mask_key = "mask_path"

    train, val, test = stratified_split(
        all_items,
        train_r=train_r,
        val_r=val_r,
        test_r=test_r,
        seed=args.seed,
        stratify=args.stratify,
        id_key=id_key,
        mask_key=mask_key,
    )

    logger.info(f"\nSplit result:  train={len(train)}  val={len(val)}  test={len(test)}")

    # ── Place files into output dirs ──────────────────────────────────────
    path_key = "path" if args.mode == "scene" else "image_path"

    for split_name, items in [("train", train), ("val", val), ("test", test)]:
        dest_dir = os.path.join(args.output, split_name)
        logger.info(f"\nPlacing {len(items)} items → {dest_dir}")

        for it in items:
            src = it.get(path_key) or it.get("path") or it.get("image_path", "")
            if src and os.path.exists(src):
                place_item(src, dest_dir, copy=use_copy, dry_run=args.dry_run)
            elif not args.dry_run:
                logger.warning(f"  Source not found: {src}")

            # Also place mask alongside scene for scene mode
            if args.mode == "scene" and it.get("mask_path"):
                masks_out = os.path.join(args.output, split_name, "masks")
                os.makedirs(masks_out, exist_ok=True)
                place_item(it["mask_path"], masks_out, copy=use_copy, dry_run=args.dry_run)

    # ── Save split text files ─────────────────────────────────────────────
    logger.info("\nSaving split files…")
    stats = save_splits(
        train=train,
        val=val,
        test=test,
        splits_dir=args.splits_dir,
        prefix=args.sensor,
        id_key=id_key,
        dry_run=args.dry_run,
    )
    stats["prefix"] = args.sensor

    # ── Summary ───────────────────────────────────────────────────────────
    print_summary(stats, zip_files, args.output, args.splits_dir, args.mode, args.dry_run)

    if args.dry_run:
        logger.info("[DRY RUN] No files were modified. Remove --dry_run to apply changes.")


if __name__ == "__main__":
    main()
