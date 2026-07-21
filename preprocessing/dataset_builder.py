"""
Dataset Builder — Full Preprocessing Pipeline Orchestrator

Runs the complete preprocessing pipeline for a folder of SAR scenes:
    1. Noise removal (median filter)
    2. Backscatter coefficient generation (sigma/beta/gamma naught)
    3. Per-scene normalization (1%-99% percentile)
    4. Patch extraction (1024×1024)
    5. Generate dataset split files (train/val/test)

Usage:
    python preprocessing/dataset_builder.py \\
        --sensor cband \\
        --input data/raw/cband \\
        --output data/processed/cband \\
        --masks_dir data/masks \\
        --patch_size 1024 \\
        --stride 512
"""

import os
import glob
import json
import argparse
import logging
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

from preprocessing.noise_filter import noise_filter_raw
from preprocessing.backscatter import (
    backscatter_coefficients, eos04_l2b_to_gamma_naught,
    sentinel1_to_sigma_naught, nisar_to_sigma_naught
)
from preprocessing.normalize import normalize_scene
from preprocessing.patch_extractor import extract_patches

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def process_eos04_l2a_scene(
    scene_folder: str,
    output_folder: str,
    masks_dir: str,
    patch_size: int = 1024,
    stride: int = 512,
    dry_run: bool = False,
) -> List[tuple]:
    """Full pipeline for a single EOS-04 L2A scene."""
    os.makedirs(output_folder, exist_ok=True)

    if not dry_run:
        # Step 1: Noise removal
        logger.info(f"[EOS-04 L2A] Noise filter: {scene_folder}")
        filtered_tif = noise_filter_raw(scene_folder)

        # Step 2: Backscatter coefficients
        logger.info(f"[EOS-04 L2A] Backscatter: {scene_folder}")
        sigma_tif, beta_tif = backscatter_coefficients(scene_folder)

        # Step 3: Normalize
        norm_tif = os.path.join(output_folder, "sigma_normalized.tif")
        normalized_tif, stats = normalize_scene(sigma_tif, norm_tif)

        # Step 4: Find mask
        scene_name = os.path.basename(scene_folder)
        mask_tif = _find_mask(scene_name, masks_dir)

        # Step 5: Extract patches
        patches = extract_patches(
            normalized_tif, mask_tif,
            output_dir=output_folder,
            patch_size=patch_size,
            stride=stride,
            scene_id=scene_name
        )
        return patches
    else:
        logger.info(f"[DRY RUN] Would process: {scene_folder}")
        return []


def process_eos04_l2b_scene(
    scene_folder: str,
    output_folder: str,
    masks_dir: str,
    patch_size: int = 1024,
    stride: int = 512,
    dry_run: bool = False,
) -> List[tuple]:
    """Full pipeline for a single EOS-04 L2B scene."""
    os.makedirs(output_folder, exist_ok=True)

    if not dry_run:
        # Step 1: Noise removal
        filtered_tif = noise_filter_raw(scene_folder)

        # Step 2: Gamma naught (L2B simplified)
        gamma_tif = eos04_l2b_to_gamma_naught(scene_folder)

        # Step 3: Normalize
        norm_tif = os.path.join(output_folder, "gamma_normalized.tif")
        normalized_tif, stats = normalize_scene(gamma_tif, norm_tif)

        # Step 4: Find mask
        scene_name = os.path.basename(scene_folder)
        mask_tif = _find_mask(scene_name, masks_dir)

        # Step 5: Extract patches
        patches = extract_patches(
            normalized_tif, mask_tif,
            output_dir=output_folder,
            patch_size=patch_size,
            stride=stride,
            scene_id=scene_name
        )
        return patches
    else:
        logger.info(f"[DRY RUN] Would process L2B: {scene_folder}")
        return []


def process_sentinel1_scene(
    vv_tif: str,
    vh_tif: str,
    output_folder: str,
    masks_dir: str,
    patch_size: int = 1024,
    stride: int = 512,
    dry_run: bool = False,
) -> List[tuple]:
    """Full pipeline for a Sentinel-1 scene (VV, VH)."""
    os.makedirs(output_folder, exist_ok=True)

    if not dry_run:
        # Sigma naught
        sigma_tif = os.path.join(output_folder, "sigma_naught.tif")
        sentinel1_to_sigma_naught(vv_tif, vh_tif, sigma_tif)

        # Normalize
        norm_tif = os.path.join(output_folder, "sigma_normalized.tif")
        normalized_tif, stats = normalize_scene(sigma_tif, norm_tif)

        # Find mask
        scene_name = os.path.basename(output_folder)
        mask_tif = _find_mask(scene_name, masks_dir)

        # Extract patches
        patches = extract_patches(
            normalized_tif, mask_tif,
            output_dir=output_folder,
            patch_size=patch_size,
            stride=stride,
            scene_id=scene_name
        )
        return patches
    else:
        logger.info(f"[DRY RUN] Would process S1: {vv_tif}")
        return []


def process_nisar_scene(
    hh_tif: str,
    hv_tif: str,
    output_folder: str,
    masks_dir: str,
    patch_size: int = 1024,
    stride: int = 512,
    dry_run: bool = False,
) -> List[tuple]:
    """Full pipeline for a NISAR S-Band scene (HH, HV)."""
    os.makedirs(output_folder, exist_ok=True)

    if not dry_run:
        # Sigma naught
        sigma_tif = os.path.join(output_folder, "sigma_naught.tif")
        nisar_to_sigma_naught(hh_tif, hv_tif, sigma_tif)

        # Normalize
        norm_tif = os.path.join(output_folder, "sigma_normalized.tif")
        normalized_tif, stats = normalize_scene(sigma_tif, norm_tif)

        # Find mask
        scene_name = os.path.basename(output_folder)
        mask_tif = _find_mask(scene_name, masks_dir)

        # Extract patches
        patches = extract_patches(
            normalized_tif, mask_tif,
            output_dir=output_folder,
            patch_size=patch_size,
            stride=stride,
            scene_id=scene_name
        )
        return patches
    else:
        logger.info(f"[DRY RUN] Would process NISAR: {hh_tif}")
        return []


def build_dataset(
    sensor: str,
    input_dir: str,
    output_dir: str,
    masks_dir: str,
    patch_size: int = 1024,
    stride: int = 512,
    l2_level: str = "l2a",
    dry_run: bool = False,
) -> None:
    """
    Build complete preprocessed patch dataset from raw scene directory.

    Args:
        sensor: 'cband_eos04' | 'cband_s1' | 'sband_nisar'
        input_dir: Directory containing raw scene subdirectories
        output_dir: Output directory for processed patches
        masks_dir: Directory containing water reference masks
        patch_size: Patch size (1024 from paper)
        stride: Stride between patches
        l2_level: 'l2a' or 'l2b' for EOS-04
        dry_run: Preview without processing
    """
    os.makedirs(output_dir, exist_ok=True)
    all_patches = []

    if sensor in ("cband_eos04", "cband"):
        scene_dirs = sorted([
            d for d in glob.glob(os.path.join(input_dir, "*/"))
            if os.path.isdir(d)
        ])
        logger.info(f"Found {len(scene_dirs)} EOS-04 scenes")

        for scene_dir in tqdm(scene_dirs, desc="Processing EOS-04 scenes"):
            scene_name = os.path.basename(scene_dir.rstrip("/\\"))
            out_scene = os.path.join(output_dir, scene_name)

            try:
                if l2_level == "l2b":
                    patches = process_eos04_l2b_scene(
                        scene_dir, out_scene, masks_dir, patch_size, stride, dry_run
                    )
                else:
                    patches = process_eos04_l2a_scene(
                        scene_dir, out_scene, masks_dir, patch_size, stride, dry_run
                    )
                all_patches.extend(patches)
            except Exception as e:
                logger.error(f"Failed on scene {scene_name}: {e}")
                continue

    elif sensor == "cband_s1":
        # Sentinel-1: look for VV/VH pairs
        vv_files = sorted(glob.glob(os.path.join(input_dir, "**", "*VV*.tif"), recursive=True))
        logger.info(f"Found {len(vv_files)} Sentinel-1 VV files")

        for vv_file in tqdm(vv_files, desc="Processing Sentinel-1 scenes"):
            vh_file = vv_file.replace("_VV_", "_VH_").replace("VV.tif", "VH.tif")
            if not os.path.exists(vh_file):
                logger.warning(f"No VH match for {vv_file}")
                continue

            scene_name = os.path.splitext(os.path.basename(vv_file))[0]
            out_scene = os.path.join(output_dir, scene_name)

            try:
                patches = process_sentinel1_scene(
                    vv_file, vh_file, out_scene, masks_dir, patch_size, stride, dry_run
                )
                all_patches.extend(patches)
            except Exception as e:
                logger.error(f"Failed on {scene_name}: {e}")
                continue

    elif sensor in ("sband_nisar", "sband"):
        # NISAR: look for HH/HV pairs
        hh_files = sorted(glob.glob(os.path.join(input_dir, "**", "*HH*.tif"), recursive=True))
        logger.info(f"Found {len(hh_files)} NISAR HH files")

        for hh_file in tqdm(hh_files, desc="Processing NISAR scenes"):
            hv_file = hh_file.replace("_HH_", "_HV_").replace("HH.tif", "HV.tif")
            if not os.path.exists(hv_file):
                logger.warning(f"No HV match for {hh_file}")
                continue

            scene_name = os.path.splitext(os.path.basename(hh_file))[0]
            out_scene = os.path.join(output_dir, scene_name)

            try:
                patches = process_nisar_scene(
                    hh_file, hv_file, out_scene, masks_dir, patch_size, stride, dry_run
                )
                all_patches.extend(patches)
            except Exception as e:
                logger.error(f"Failed on {scene_name}: {e}")
                continue

    else:
        raise ValueError(f"Unknown sensor: {sensor}. Use cband, cband_s1, sband, sband_nisar")

    # Save patch manifest
    if not dry_run:
        manifest_path = os.path.join(output_dir, "patch_manifest.json")
        manifest = [{"image": p[0], "mask": p[1]} for p in all_patches]
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        logger.info(f"Manifest saved: {manifest_path} ({len(all_patches)} patches)")


def _find_mask(scene_name: str, masks_dir: str) -> Optional[str]:
    """Find a water reference mask matching a scene name."""
    if masks_dir is None or not os.path.isdir(masks_dir):
        return None

    # Try exact match
    exact = os.path.join(masks_dir, f"{scene_name}_mask.tif")
    if os.path.exists(exact):
        return exact

    # Try partial match
    matches = glob.glob(os.path.join(masks_dir, f"*{scene_name}*.tif"))
    if matches:
        return matches[0]

    # Try JRC or NDWI mask
    jrc = os.path.join(masks_dir, "jrc_water.tif")
    if os.path.exists(jrc):
        return jrc

    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build SAR patch dataset")
    parser.add_argument("--sensor", type=str, required=True,
                        choices=["cband", "cband_eos04", "cband_s1", "sband", "sband_nisar"],
                        help="Sensor type")
    parser.add_argument("--input", type=str, required=True, help="Input raw data directory")
    parser.add_argument("--output", type=str, required=True, help="Output processed directory")
    parser.add_argument("--masks_dir", type=str, default=None, help="Water masks directory")
    parser.add_argument("--patch_size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--l2_level", type=str, default="l2a", choices=["l2a", "l2b"])
    parser.add_argument("--dry_run", action="store_true", help="Preview without processing")
    args = parser.parse_args()

    build_dataset(
        sensor=args.sensor,
        input_dir=args.input,
        output_dir=args.output,
        masks_dir=args.masks_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        l2_level=args.l2_level,
        dry_run=args.dry_run,
    )
