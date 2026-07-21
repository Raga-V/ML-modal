"""
Full-Scene Inference — Single-pass and Multi-pass

Runs inference on complete SAR scenes (not patches) by:
    1. Tiling the scene into 1024×1024 patches
    2. Running model on each patch
    3. Stitching patches back with Gaussian-weighted blending
    4. Writing output GeoTIFF preserving spatial reference

Supports:
    - Single-pass inference (paper: preferred, avg 0.0237s/patch)
    - Multi-pass TTA (paper Table 3: 3-pass, marginal improvement)
    - Teacher model (C-Band) and Student model (S-Band KD)

Usage:
    python inference/infer_scene.py \\
        --scene data/raw/sband/my_scene \\
        --checkpoint weights/student/best_model.pth \\
        --config configs/student_sband.yaml \\
        --output results/my_scene_water_mask.tif \\
        --multi_pass 1
"""

import os
import sys
import yaml
import argparse
import logging
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal
from typing import Optional, Tuple
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.segformer_adapter import build_model
from preprocessing.noise_filter import noise_filter_raw
from preprocessing.backscatter import backscatter_coefficients, nisar_to_sigma_naught
from preprocessing.normalize import normalize_scene, load_norm_stats
from preprocessing.patch_extractor import get_patch_grid
from inference.stitch_patches import GaussianStitcher

gdal.UseExceptions()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def infer_scene(
    scene_path: str,
    model,
    device: torch.device,
    output_tif: str,
    patch_size: int = 1024,
    stride: int = 512,
    multi_pass: int = 1,
    sensor: str = "sband",
    fp16: bool = True,
    norm_stats: Optional[dict] = None,
) -> str:
    """
    Run full-scene inference on a SAR scene.

    Args:
        scene_path: Path to scene folder or pre-processed sigma TIF
        model: Trained SARSegFormer (eval mode)
        device: Compute device
        output_tif: Output binary water mask GeoTIFF
        patch_size: Inference patch size (1024 from paper)
        stride: Stride for overlapping patches (512)
        multi_pass: Number of inference passes for TTA
        sensor: 'cband' | 'sband' (determines preprocessing)
        fp16: Use half precision inference
        norm_stats: Optional pre-computed normalization stats dict

    Returns:
        Path to output water mask TIF
    """
    # ── Preprocess scene ──────────────────────────────────────────────────
    if os.path.isdir(scene_path):
        sigma_tif = _preprocess_scene_folder(scene_path, sensor)
    elif scene_path.endswith(".tif"):
        sigma_tif = scene_path
    else:
        raise ValueError(f"scene_path must be a folder or .tif file: {scene_path}")

    # Normalize
    norm_tif = sigma_tif.replace(".tif", "_norm_inference.tif")
    if not os.path.exists(norm_tif):
        logger.info("Normalizing scene for inference...")
        norm_tif, norm_stats = normalize_scene(
            sigma_tif, norm_tif, stats=norm_stats
        )
    else:
        logger.info(f"Using cached normalized scene: {norm_tif}")

    # ── Load scene ────────────────────────────────────────────────────────
    raster = gdal.Open(norm_tif, gdal.GA_ReadOnly)
    rows = raster.RasterYSize
    cols = raster.RasterXSize
    n_bands = raster.RasterCount

    scene_data = np.stack(
        [raster.GetRasterBand(b + 1).ReadAsArray().astype(np.float32)
         for b in range(n_bands)],
        axis=0,
    )  # (C, H, W)

    geo_transform = raster.GetGeoTransform()
    projection = raster.GetProjection()
    raster = None

    logger.info(f"Scene loaded: {rows}×{cols} px, {n_bands} bands")

    # Pad to multiples of patch_size
    pad_rows = (patch_size - rows % patch_size) % patch_size
    pad_cols = (patch_size - cols % patch_size) % patch_size

    if pad_rows > 0 or pad_cols > 0:
        scene_data = np.pad(
            scene_data, ((0, 0), (0, pad_rows), (0, pad_cols)), mode="reflect"
        )

    padded_rows, padded_cols = scene_data.shape[1], scene_data.shape[2]

    # ── Initialize stitcher ───────────────────────────────────────────────
    stitcher = GaussianStitcher(
        output_shape=(padded_rows, padded_cols),
        num_classes=2,
        patch_size=patch_size,
    )

    # ── Get patch grid ────────────────────────────────────────────────────
    patch_positions = get_patch_grid(padded_rows, padded_cols, patch_size, stride)
    logger.info(f"Running inference on {len(patch_positions)} patches ({multi_pass}-pass)")

    # ── Inference ─────────────────────────────────────────────────────────
    model.eval()

    with torch.no_grad():
        for r, c in tqdm(patch_positions, desc="Inference"):
            patch = scene_data[:, r:r + patch_size, c:c + patch_size]
            patch_tensor = torch.from_numpy(patch).unsqueeze(0).to(device)  # (1, C, H, W)

            if multi_pass == 1:
                with torch.cuda.amp.autocast(enabled=fp16):
                    outputs = model(pixel_values=patch_tensor)
                logits = outputs.logits  # (1, 2, H/4, W/4)

            else:
                # TTA
                from evaluation.evaluate import _multi_pass_inference
                logits = _multi_pass_inference(model, patch_tensor, multi_pass, fp16)

            # Upsample to patch size
            logits = F.interpolate(
                logits, size=(patch_size, patch_size), mode="bilinear", align_corners=False
            )
            probs = F.softmax(logits, dim=1)  # (1, 2, H, W)
            stitcher.add_patch(probs[0].cpu().numpy(), r, c)

    # ── Stitch and argmax ─────────────────────────────────────────────────
    final_probs = stitcher.get_result()  # (2, padded_H, padded_W)
    water_mask = final_probs.argmax(axis=0).astype(np.uint8)

    # Crop back to original size
    water_mask = water_mask[:rows, :cols]

    # ── Write output ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(output_tif)), exist_ok=True)
    driver = gdal.GetDriverByName("GTiff")
    out = driver.Create(
        output_tif, cols, rows, 1, gdal.GDT_Byte,
        options=["COMPRESS=LZW", "TILED=YES"]
    )
    out.SetGeoTransform(geo_transform)
    out.SetProjection(projection)
    out.GetRasterBand(1).WriteArray(water_mask)
    out.GetRasterBand(1).SetNoDataValue(255)
    out.FlushCache()
    out = None

    logger.info(f"Water mask saved: {output_tif}")
    water_pct = 100 * (water_mask == 1).sum() / (rows * cols)
    logger.info(f"Water coverage: {water_pct:.2f}%")
    return output_tif


def _preprocess_scene_folder(scene_folder: str, sensor: str) -> str:
    """Run preprocessing pipeline on a raw scene folder."""
    if sensor in ("cband", "cband_eos04"):
        logger.info(f"Preprocessing EOS-04 scene: {scene_folder}")
        filtered_tif = noise_filter_raw(scene_folder)
        sigma_tif, _ = backscatter_coefficients(scene_folder)

    elif sensor == "sband":
        logger.info(f"Preprocessing NISAR S-Band scene: {scene_folder}")
        # Find HH and HV files
        import glob
        hh_files = glob.glob(os.path.join(scene_folder, "**", "*HH*.tif"), recursive=True)
        hv_files = glob.glob(os.path.join(scene_folder, "**", "*HV*.tif"), recursive=True)

        if not hh_files or not hv_files:
            # Try filtered TIF directly
            filtered = glob.glob(os.path.join(scene_folder, "raw_filtered_median.tif"))
            if filtered:
                sigma_tif = filtered[0].replace("raw_filtered_median.tif", "sigmanought.tif")
                if not os.path.exists(sigma_tif):
                    sigma_tif, _ = backscatter_coefficients(scene_folder)
                return sigma_tif
            raise FileNotFoundError(f"No HH/HV TIF files found in {scene_folder}")

        sigma_tif = os.path.join(scene_folder, "sigma_naught.tif")
        nisar_to_sigma_naught(hh_files[0], hv_files[0], sigma_tif)

    else:
        raise ValueError(f"Unknown sensor: {sensor}")

    return sigma_tif


def main():
    parser = argparse.ArgumentParser(description="Full-scene SAR water body inference")
    parser.add_argument("--scene", type=str, required=True,
                        help="Scene folder or preprocessed sigma TIF path")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Model checkpoint path (.pth)")
    parser.add_argument("--config", type=str, required=True,
                        help="YAML config path")
    parser.add_argument("--output", type=str, required=True,
                        help="Output water mask GeoTIFF path")
    parser.add_argument("--multi_pass", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--sensor", type=str, default="sband",
                        choices=["cband", "cband_eos04", "sband"])
    parser.add_argument("--patch_size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    model_cfg = config["model"]
    model = build_model(
        variant=model_cfg.get("variant", "b0"),
        num_labels=model_cfg.get("num_labels", 2),
        in_channels=model_cfg.get("input_channels", 2),
        local_weights=args.checkpoint,
    ).to(device)

    infer_scene(
        scene_path=args.scene,
        model=model,
        device=device,
        output_tif=args.output,
        patch_size=args.patch_size,
        stride=args.stride,
        multi_pass=args.multi_pass,
        sensor=args.sensor,
        fp16=config["training"].get("fp16", True),
    )


if __name__ == "__main__":
    main()
