"""
Patch Extractor — SAR Preprocessing
Extracts 1024×1024 overlapping patches from full-scene SAR TIFs.

From the reference paper:
    - Patch size: 1024×1024 pixels
    - Uses overlapping patches for comprehensive coverage
    - Paired with water reference masks
"""

import os
import numpy as np
from osgeo import gdal
from typing import List, Tuple, Optional
import logging

gdal.UseExceptions()
logger = logging.getLogger(__name__)


def extract_patches(
    image_tif: str,
    mask_tif: Optional[str],
    output_dir: str,
    patch_size: int = 1024,
    stride: int = 512,
    min_valid_ratio: float = 0.1,
    scene_id: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """
    Extract overlapping patches from SAR image and corresponding mask.

    Args:
        image_tif: Path to 2-band SAR GeoTIFF (HH, HV)
        mask_tif: Path to binary water mask GeoTIFF (0=non-water, 1=water, 255=no-data)
                  Pass None if mask is not available (for unlabeled distillation data)
        output_dir: Directory to write patch files
        patch_size: Patch size in pixels (1024 from paper)
        stride: Step size between patches (512 = 50% overlap)
        min_valid_ratio: Minimum fraction of valid (non-nodata) pixels required
        scene_id: Identifier prefix for patch filenames

    Returns:
        List of (image_patch_path, mask_patch_path) tuples
    """
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "masks"), exist_ok=True)

    raster = gdal.Open(image_tif, gdal.GA_ReadOnly)
    if raster is None:
        raise RuntimeError(f"Cannot open image TIF: {image_tif}")

    rows = raster.RasterYSize
    cols = raster.RasterXSize
    n_bands = raster.RasterCount

    # Load full scene into memory (float32)
    image_data = np.stack(
        [raster.GetRasterBand(b + 1).ReadAsArray().astype(np.float32)
         for b in range(n_bands)],
        axis=0
    )  # Shape: (n_bands, rows, cols)

    geo_transform = raster.GetGeoTransform()
    projection = raster.GetProjection()
    raster = None

    # Load mask if available
    mask_data = None
    if mask_tif is not None and os.path.exists(mask_tif):
        mask_raster = gdal.Open(mask_tif, gdal.GA_ReadOnly)
        if mask_raster is not None:
            mask_data = mask_raster.GetRasterBand(1).ReadAsArray().astype(np.uint8)
            mask_raster = None

    if scene_id is None:
        scene_id = os.path.splitext(os.path.basename(image_tif))[0]

    patch_pairs = []
    patch_idx = 0

    # Pad image and mask to avoid edge issues
    pad_rows = (patch_size - rows % patch_size) % patch_size
    pad_cols = (patch_size - cols % patch_size) % patch_size

    if pad_rows > 0 or pad_cols > 0:
        image_data = np.pad(
            image_data,
            ((0, 0), (0, pad_rows), (0, pad_cols)),
            mode="reflect"
        )
        if mask_data is not None:
            mask_data = np.pad(
                mask_data,
                ((0, pad_rows), (0, pad_cols)),
                constant_values=255  # ignore index
            )

    padded_rows = image_data.shape[1]
    padded_cols = image_data.shape[2]

    row_starts = list(range(0, padded_rows - patch_size + 1, stride))
    col_starts = list(range(0, padded_cols - patch_size + 1, stride))

    # Ensure last row/col is covered
    if row_starts[-1] + patch_size < padded_rows:
        row_starts.append(padded_rows - patch_size)
    if col_starts[-1] + patch_size < padded_cols:
        col_starts.append(padded_cols - patch_size)

    for r in row_starts:
        for c in col_starts:
            img_patch = image_data[:, r:r + patch_size, c:c + patch_size]

            # Skip patches with too many no-data pixels
            valid_mask = img_patch[0] != 0
            valid_ratio = valid_mask.sum() / (patch_size * patch_size)
            if valid_ratio < min_valid_ratio:
                continue

            # Write image patch
            img_patch_path = os.path.join(
                output_dir, "images", f"{scene_id}_r{r:05d}_c{c:05d}.tif"
            )
            _write_patch_tif(
                img_patch_path, img_patch, n_bands, patch_size,
                geo_transform, projection, r, c
            )

            # Write mask patch
            mask_patch_path = None
            if mask_data is not None:
                mask_patch = mask_data[r:r + patch_size, c:c + patch_size]
                mask_patch_path = os.path.join(
                    output_dir, "masks", f"{scene_id}_r{r:05d}_c{c:05d}.tif"
                )
                _write_mask_patch_tif(
                    mask_patch_path, mask_patch, patch_size,
                    geo_transform, projection, r, c
                )

            patch_pairs.append((img_patch_path, mask_patch_path))
            patch_idx += 1

    logger.info(
        f"Extracted {patch_idx} patches from {scene_id} "
        f"(scene: {rows}×{cols}, stride: {stride})"
    )
    return patch_pairs


def _write_patch_tif(
    output_path: str,
    patch: np.ndarray,
    n_bands: int,
    patch_size: int,
    geo_transform: tuple,
    projection: str,
    row_offset: int,
    col_offset: int,
) -> None:
    """Write an image patch as GeoTIFF with correct geotransform."""
    # Adjust geotransform to patch origin
    x_orig = geo_transform[0] + col_offset * geo_transform[1]
    y_orig = geo_transform[3] + row_offset * geo_transform[5]
    patch_gt = (x_orig, geo_transform[1], geo_transform[2],
                y_orig, geo_transform[4], geo_transform[5])

    driver = gdal.GetDriverByName("GTiff")
    out = driver.Create(
        output_path, patch_size, patch_size, n_bands, gdal.GDT_Float32,
        options=["COMPRESS=LZW"]
    )
    out.SetGeoTransform(patch_gt)
    out.SetProjection(projection)

    for b in range(n_bands):
        out.GetRasterBand(b + 1).WriteArray(patch[b])
        out.GetRasterBand(b + 1).SetNoDataValue(0)

    out.FlushCache()
    out = None


def _write_mask_patch_tif(
    output_path: str,
    mask_patch: np.ndarray,
    patch_size: int,
    geo_transform: tuple,
    projection: str,
    row_offset: int,
    col_offset: int,
) -> None:
    """Write a mask patch as GeoTIFF."""
    x_orig = geo_transform[0] + col_offset * geo_transform[1]
    y_orig = geo_transform[3] + row_offset * geo_transform[5]
    patch_gt = (x_orig, geo_transform[1], geo_transform[2],
                y_orig, geo_transform[4], geo_transform[5])

    driver = gdal.GetDriverByName("GTiff")
    out = driver.Create(
        output_path, patch_size, patch_size, 1, gdal.GDT_Byte,
        options=["COMPRESS=LZW"]
    )
    out.SetGeoTransform(patch_gt)
    out.SetProjection(projection)
    out.GetRasterBand(1).WriteArray(mask_patch)
    out.GetRasterBand(1).SetNoDataValue(255)

    out.FlushCache()
    out = None


def get_patch_grid(
    rows: int,
    cols: int,
    patch_size: int,
    stride: int,
) -> List[Tuple[int, int]]:
    """
    Get the list of (row_start, col_start) for patch grid.
    Used during inference for full-scene tiling.
    """
    row_starts = list(range(0, rows - patch_size + 1, stride))
    col_starts = list(range(0, cols - patch_size + 1, stride))

    if not row_starts or row_starts[-1] + patch_size < rows:
        row_starts.append(max(0, rows - patch_size))
    if not col_starts or col_starts[-1] + patch_size < cols:
        col_starts.append(max(0, cols - patch_size))

    return [(r, c) for r in row_starts for c in col_starts]
