"""
Per-Scene Normalization — SAR Preprocessing

From the reference paper:
    - "per-scene normalization strategy was proven effective"
    - Normalization: 0-1 using 1%-99% percentile clipping
    - Enables generalization across different C-band SAR sensors
      (Sentinel-1 and EOS-04) and radiometric products
"""

import os
import json
import numpy as np
from osgeo import gdal
from typing import Optional, Tuple
import logging

gdal.UseExceptions()
logger = logging.getLogger(__name__)


def compute_scene_stats(
    image_tif: str,
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
    nodata_value: float = 0.0,
) -> dict:
    """
    Compute per-scene normalization statistics (percentile-based).

    Computes per-band [p_low, p_high] percentiles on valid (non-nodata) pixels.

    Args:
        image_tif: Path to input SAR GeoTIFF
        percentile_low: Lower percentile (paper: 1%)
        percentile_high: Upper percentile (paper: 99%)
        nodata_value: Pixel value to exclude from statistics

    Returns:
        Dict with 'band_{n}_min', 'band_{n}_max' for each band
    """
    raster = gdal.Open(image_tif, gdal.GA_ReadOnly)
    if raster is None:
        raise RuntimeError(f"Cannot open: {image_tif}")

    stats = {
        "image_tif": image_tif,
        "percentile_low": percentile_low,
        "percentile_high": percentile_high,
        "n_bands": raster.RasterCount,
    }

    for b in range(1, raster.RasterCount + 1):
        arr = raster.GetRasterBand(b).ReadAsArray().astype(np.float32)
        valid_pixels = arr[arr != nodata_value]

        if len(valid_pixels) == 0:
            logger.warning(f"Band {b}: all pixels are nodata. Using [0, 1].")
            p_low, p_high = 0.0, 1.0
        else:
            p_low = float(np.percentile(valid_pixels, percentile_low))
            p_high = float(np.percentile(valid_pixels, percentile_high))

            if p_high <= p_low:
                logger.warning(f"Band {b}: p_low >= p_high. Adjusting.")
                p_high = p_low + 1e-6

        stats[f"band_{b}_min"] = p_low
        stats[f"band_{b}_max"] = p_high

    raster = None
    return stats


def normalize_scene(
    image_tif: str,
    output_tif: str,
    stats: Optional[dict] = None,
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
    nodata_value: float = 0.0,
    save_stats: bool = True,
) -> Tuple[str, dict]:
    """
    Normalize a SAR scene to [0, 1] using per-scene percentile clipping.

    The normalization formula:
        x_norm = clip((x - p_low) / (p_high - p_low), 0, 1)

    where p_low, p_high are the 1%-99% percentiles of valid pixels.
    nodata pixels (== 0) remain 0 after normalization.

    Args:
        image_tif: Input SAR GeoTIFF path
        output_tif: Output normalized GeoTIFF path
        stats: Pre-computed stats dict. If None, computed on-the-fly.
        percentile_low: Lower percentile cutoff
        percentile_high: Upper percentile cutoff
        nodata_value: Pixel value treated as no-data
        save_stats: If True, saves stats JSON alongside output_tif

    Returns:
        Tuple of (output_tif, stats_dict)
    """
    raster = gdal.Open(image_tif, gdal.GA_ReadOnly)
    if raster is None:
        raise RuntimeError(f"Cannot open: {image_tif}")

    rows = raster.RasterYSize
    cols = raster.RasterXSize
    n_bands = raster.RasterCount

    if stats is None:
        stats = compute_scene_stats(image_tif, percentile_low, percentile_high, nodata_value)

    driver = gdal.GetDriverByName("GTiff")
    out = driver.Create(
        output_tif, cols, rows, n_bands, gdal.GDT_Float32,
        options=["COMPRESS=LZW", "TILED=YES"]
    )
    out.SetGeoTransform(raster.GetGeoTransform())
    out.SetProjection(raster.GetProjection())

    for b in range(1, n_bands + 1):
        arr = raster.GetRasterBand(b).ReadAsArray().astype(np.float32)
        nodata_mask = arr == nodata_value

        p_low = stats[f"band_{b}_min"]
        p_high = stats[f"band_{b}_max"]

        # Normalize to [0, 1]
        arr_norm = (arr - p_low) / (p_high - p_low)
        arr_norm = np.clip(arr_norm, 0.0, 1.0)

        # Restore no-data pixels
        arr_norm[nodata_mask] = 0.0

        out_band = out.GetRasterBand(b)
        out_band.WriteArray(arr_norm)
        out_band.SetNoDataValue(0)

    out.FlushCache()
    out = None
    raster = None

    # Save stats as JSON for inference-time normalization
    if save_stats:
        stats_path = output_tif.replace(".tif", "_norm_stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Normalization stats saved: {stats_path}")

    logger.info(f"Normalized scene written: {output_tif}")
    return output_tif, stats


def normalize_patch(
    patch: np.ndarray,
    stats: dict,
    nodata_value: float = 0.0,
) -> np.ndarray:
    """
    Apply pre-computed scene stats to normalize a patch (at inference time).

    Args:
        patch: Float32 numpy array of shape (C, H, W)
        stats: Dict with 'band_N_min', 'band_N_max' keys
        nodata_value: No-data pixel value

    Returns:
        Normalized patch in [0, 1], shape (C, H, W)
    """
    patch_norm = patch.copy().astype(np.float32)
    n_bands = patch.shape[0]

    for b in range(n_bands):
        nodata_mask = patch[b] == nodata_value
        p_low = stats.get(f"band_{b + 1}_min", 0.0)
        p_high = stats.get(f"band_{b + 1}_max", 1.0)

        patch_norm[b] = (patch[b] - p_low) / max(p_high - p_low, 1e-8)
        patch_norm[b] = np.clip(patch_norm[b], 0.0, 1.0)
        patch_norm[b][nodata_mask] = 0.0

    return patch_norm


def load_norm_stats(stats_json: str) -> dict:
    """Load normalization statistics from a saved JSON file."""
    with open(stats_json, "r") as f:
        return json.load(f)
