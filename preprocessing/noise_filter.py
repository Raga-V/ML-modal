"""
Noise Filter Module — SAR Preprocessing
Applies median filter to HH and HV bands to remove SAR speckle noise.
Based on the exact implementation shown in the reference paper slides.

Pipeline: Raw SAR → Median Filter (5×5) → raw_filtered_median.tif
"""

import os
import numpy as np
from scipy.ndimage import median_filter
from osgeo import gdal
import logging

gdal.UseExceptions()
logger = logging.getLogger(__name__)


def noise_filter_raw(
    dataset_folder: str,
    filter_size: int = 5,
    fill_below: bool = True,
) -> str:
    """
    Apply median filter to HH and HV SAR bands.

    Exactly replicates the `noiseFilterRaw` function from the reference paper:
    - Opens HH and HV imagery TIFs using GDAL
    - Applies 5×5 median filter from scipy
    - Sets negative/zero values back to 0
    - Writes 2-band output GeoTIFF (Band1=HH, Band2=HV)

    Args:
        dataset_folder: Path to scene folder containing scene_HH/ and scene_HV/
        filter_size: Kernel size for median filter (paper uses 5)
        fill_below: If True, mask out pixel values == 0 after filtering

    Returns:
        Path to the filtered output TIF: <dataset_folder>/raw_filtered_median.tif
    """
    logger.info("Applying median filter")

    hv_file = os.path.join(dataset_folder, "scene_HV", "imagery_HV.tif")
    hh_file = os.path.join(dataset_folder, "scene_HH", "imagery_HH.tif")

    if not os.path.exists(hv_file):
        raise FileNotFoundError(f"HV band not found: {hv_file}")
    if not os.path.exists(hh_file):
        raise FileNotFoundError(f"HH band not found: {hh_file}")

    hv_raster = gdal.Open(hv_file, gdal.GA_ReadOnly)
    hh_raster = gdal.Open(hh_file, gdal.GA_ReadOnly)

    if hv_raster is None or hh_raster is None:
        raise RuntimeError("Failed to open SAR raster files with GDAL.")

    hv_raster_array = hv_raster.ReadAsArray().astype(np.float32)
    hh_raster_array = hh_raster.ReadAsArray().astype(np.float32)

    rows, cols = hv_raster.RasterYSize, hv_raster.RasterXSize

    filtered_sigma_naught_tif_file = os.path.join(
        dataset_folder, "raw_filtered_median.tif"
    )

    driver = gdal.GetDriverByName("GTiff")
    out_raster = driver.Create(
        filtered_sigma_naught_tif_file,
        cols,
        rows,
        2,
        gdal.GDT_Float32,
        options=["COMPRESS=LZW", "TILED=YES"],
    )
    out_raster.SetGeoTransform(hh_raster.GetGeoTransform())
    out_raster.SetProjection(hh_raster.GetProjection())

    # Apply median filter to HH band (Band 1)
    b1 = median_filter(hh_raster_array, size=(filter_size, filter_size))
    if fill_below:
        b1[hh_raster_array == 0] = 0

    # Apply median filter to HV band (Band 2)
    b2 = median_filter(hv_raster_array, size=(filter_size, filter_size))
    if fill_below:
        b2[hv_raster_array == 0] = 0

    logger.info("Writing filtered raw raster")

    out_band1 = out_raster.GetRasterBand(1)
    out_band1.WriteArray(b1)
    out_band1.SetNoDataValue(0)

    out_band2 = out_raster.GetRasterBand(2)
    out_band2.WriteArray(b2)
    out_band2.SetNoDataValue(0)

    out_raster.SetProjection(hh_raster.GetProjection())
    out_raster.FlushCache()
    out_raster = None
    hh_raster = None
    hv_raster = None

    logger.info(f"Filtered raster written: {filtered_sigma_naught_tif_file}")
    return filtered_sigma_naught_tif_file


def noise_filter_tif(
    input_tif: str,
    output_tif: str,
    filter_size: int = 5,
) -> str:
    """
    Apply median filter to an arbitrary 2-band GeoTIFF (for general use).

    Args:
        input_tif: Path to input 2-band GeoTIFF (Band1=HH, Band2=HV)
        output_tif: Output path
        filter_size: Median filter kernel size

    Returns:
        Path to filtered output TIF
    """
    raster = gdal.Open(input_tif, gdal.GA_ReadOnly)
    if raster is None:
        raise RuntimeError(f"Cannot open {input_tif}")

    rows = raster.RasterYSize
    cols = raster.RasterXSize
    n_bands = raster.RasterCount

    driver = gdal.GetDriverByName("GTiff")
    out_raster = driver.Create(
        output_tif,
        cols,
        rows,
        n_bands,
        gdal.GDT_Float32,
        options=["COMPRESS=LZW", "TILED=YES"],
    )
    out_raster.SetGeoTransform(raster.GetGeoTransform())
    out_raster.SetProjection(raster.GetProjection())

    for b in range(1, n_bands + 1):
        band_array = raster.GetRasterBand(b).ReadAsArray().astype(np.float32)
        no_data_mask = band_array == 0
        filtered = median_filter(band_array, size=(filter_size, filter_size))
        filtered[no_data_mask] = 0

        out_band = out_raster.GetRasterBand(b)
        out_band.WriteArray(filtered)
        out_band.SetNoDataValue(0)

    out_raster.FlushCache()
    out_raster = None
    raster = None

    return output_tif
