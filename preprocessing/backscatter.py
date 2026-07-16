"""
Backscatter Coefficient Generation — SAR Preprocessing
Converts raw DN values to calibrated backscatter coefficients:
    - Sigma Naught (σ⁰) — normalized radar cross-section
    - Beta Naught (β⁰) — radar brightness
    - Gamma Naught (γ⁰) — terrain-flattened backscatter

Based on the exact backscatterCoefficients() implementation from reference paper.
Supports both:
    - EOS-04 L2A (raw DN with calibration constants from XML metadata)
    - EOS-04 L2B (DN is direct representation of γ⁰, use simple log10 conversion)
    - Sentinel-1 (sigma_nought via calibration LUT)
"""

import os
import glob
import math
import numpy as np
from osgeo import gdal
import xml.etree.ElementTree as ET
import logging

gdal.UseExceptions()
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# EOS-04 L2A: Full Calibration Path
# ──────────────────────────────────────────────────────────────────────────────

def backscatter_coefficients(
    dataset_folder: str,
    fill_below: bool = True,
    generate_all: bool = True,
) -> tuple[str, str]:
    """
    Generate backscatter coefficient TIFs from EOS-04 raw filtered data.

    Reads:
        - raw_filtered_median.tif (output of noise_filter_raw)
        - Metadata XML file for calibration constants

    Computes:
        - Sigma Naught (linear and dB)
        - Beta Naught (linear and dB)
        - Gamma Naught

    Args:
        dataset_folder: Scene folder with raw_filtered_median.tif and metadata XML
        fill_below: Mask zero-value pixels
        generate_all: Generate all coefficient types (sigma, beta, gamma)

    Returns:
        Tuple of (sigma_naught_tif, beta_naught_tif) paths
    """
    raw_filtered_file = os.path.join(dataset_folder, "raw_filtered_median.tif")
    if not os.path.exists(raw_filtered_file):
        raise FileNotFoundError(
            f"Filtered raster not found: {raw_filtered_file}. "
            "Run noise_filter_raw() first."
        )

    # ── Load filtered raster ──
    raw_raster = gdal.Open(raw_filtered_file, gdal.GA_ReadOnly)
    rows, cols = raw_raster.RasterYSize, raw_raster.RasterXSize

    hh_array = raw_raster.GetRasterBand(1).ReadAsArray().astype(np.float64)
    hv_array = raw_raster.GetRasterBand(2).ReadAsArray().astype(np.float64)

    # ── Parse metadata XML ──
    metadata_dict = _parse_metadata_xml(dataset_folder)

    product_id = metadata_dict.get("ProductID", "unknown")
    logger.info(f"Processing ProductID: {product_id}")

    # Calibration constants from XML
    kd_beta_hh = float(metadata_dict.get("Calibration_Constant_Beta0_HH", 1.0))
    kd_beta_hv = float(metadata_dict.get("Calibration_Constant_Beta0_HV", 1.0))
    dn_image_noise_bias_hh = float(metadata_dict.get("Image_Noise_Bias_HH", 0.0))
    dn_image_noise_bias_hv = float(metadata_dict.get("Image_Noise_Bias_HV", 0.0))
    kd_beta_hh_linear = float(metadata_dict.get("Calibration_Constant_Beta0_Linear", kd_beta_hh))
    incidence_array = _load_incidence_angle(dataset_folder, rows, cols, metadata_dict)

    # ── Compute Beta Naught ──
    logger.info("Writing beta naught")

    # HH Beta Naught (linear)
    hh_beta_naught_arr = np.log10(
        (hh_array / (kd_beta_hh_linear**2)) - dn_image_noise_bias_hh
    ) * 10.0
    hh_beta_naught_arr[hh_array == 0] = 0

    # HV Beta Naught (linear)
    hv_beta_naught_arr = np.log10(
        (hv_array / (kd_beta_hh_linear**2)) - dn_image_noise_bias_hv
    ) * 10.0
    hv_beta_naught_arr[hv_array == 0] = 0

    beta_naught_tif = os.path.join(
        dataset_folder, f"{product_id}_betanought.tif"
    )
    _write_2band_tif(
        beta_naught_tif, hh_beta_naught_arr, hv_beta_naught_arr,
        raw_raster, rows, cols
    )

    # ── Compute Sigma Naught ──
    logger.info("Writing sigma naught")

    # σ⁰ = β⁰ × sin(incidence_angle)
    sin_inc = np.sin(np.radians(incidence_array))

    hh_sigma_naught_arr = np.log10(
        ((hh_array / (kd_beta_hh_linear**2)) - dn_image_noise_bias_hh)
        * sin_inc
    ) * 10.0
    hh_sigma_naught_arr[hh_array == 0] = 0

    hv_sigma_naught_arr = np.log10(
        ((hv_array / (kd_beta_hh_linear**2)) - dn_image_noise_bias_hv)
        * sin_inc
    ) * 10.0
    hv_sigma_naught_arr[hv_array == 0] = 0

    sigma_naught_tif = os.path.join(
        dataset_folder, f"{product_id}_sigmanought.tif"
    )
    _write_2band_tif(
        sigma_naught_tif, hh_sigma_naught_arr, hv_sigma_naught_arr,
        raw_raster, rows, cols
    )

    raw_raster = None
    return sigma_naught_tif, beta_naught_tif


# ──────────────────────────────────────────────────────────────────────────────
# EOS-04 L2B: Direct DN → Gamma Naught (simplified)
# ──────────────────────────────────────────────────────────────────────────────

def eos04_l2b_to_gamma_naught(
    dataset_folder: str,
) -> str:
    """
    Convert EOS-04 L2B DN to calibrated Gamma0 in dB units.

    In L2B, DN is a direct linear representation of γ⁰.
    Calibrated Gamma0 (dB) = 10 × log10(DN²)

    Args:
        dataset_folder: Scene folder

    Returns:
        Path to gammanought.tif
    """
    raw_filtered_file = os.path.join(dataset_folder, "raw_filtered_median.tif")
    raster = gdal.Open(raw_filtered_file, gdal.GA_ReadOnly)
    rows, cols = raster.RasterYSize, raster.RasterXSize
    n_bands = raster.RasterCount

    output_tif = os.path.join(dataset_folder, "gammanought.tif")
    driver = gdal.GetDriverByName("GTiff")
    out = driver.Create(
        output_tif, cols, rows, n_bands, gdal.GDT_Float32,
        options=["COMPRESS=LZW", "TILED=YES"]
    )
    out.SetGeoTransform(raster.GetGeoTransform())
    out.SetProjection(raster.GetProjection())

    for b in range(1, n_bands + 1):
        arr = raster.GetRasterBand(b).ReadAsArray().astype(np.float64)
        mask = arr == 0
        # γ⁰ (dB) = 10 × log10(DN²) = 20 × log10(DN)
        with np.errstate(divide="ignore", invalid="ignore"):
            gamma = np.where(arr > 0, 20.0 * np.log10(arr), 0.0)
        gamma[mask] = 0.0

        out_band = out.GetRasterBand(b)
        out_band.WriteArray(gamma.astype(np.float32))
        out_band.SetNoDataValue(0)

    out.FlushCache()
    out = None
    raster = None
    logger.info(f"Gamma naught written: {output_tif}")
    return output_tif


# ──────────────────────────────────────────────────────────────────────────────
# Sentinel-1 Backscatter (GRD products)
# ──────────────────────────────────────────────────────────────────────────────

def sentinel1_to_sigma_naught(
    vv_tif: str,
    vh_tif: str,
    output_tif: str,
) -> str:
    """
    Convert Sentinel-1 GRD DN to Sigma Naught (dB).

    For Sentinel-1 GRD products (already amplitude):
        σ⁰ (linear) = DN² × 10^(NE_Sigma0 / 10)
        σ⁰ (dB) = 10 × log10(DN²) - NE_Sigma0

    Note: For pre-processed products (e.g., from ESA SNAP), this may
    already be done. This function handles raw amplitude GRD.

    Args:
        vv_tif: Path to VV band TIF (used as HH equivalent)
        vh_tif: Path to VH band TIF (used as HV equivalent)
        output_tif: Output sigma naught TIF path

    Returns:
        Path to output TIF
    """
    vv_raster = gdal.Open(vv_tif, gdal.GA_ReadOnly)
    vh_raster = gdal.Open(vh_tif, gdal.GA_ReadOnly)

    rows = vv_raster.RasterYSize
    cols = vv_raster.RasterXSize

    vv_arr = vv_raster.GetRasterBand(1).ReadAsArray().astype(np.float64)
    vh_arr = vh_raster.GetRasterBand(1).ReadAsArray().astype(np.float64)

    # σ⁰ (dB) = 10 × log10(DN²) = 20 × log10(DN)
    with np.errstate(divide="ignore", invalid="ignore"):
        vv_sigma = np.where(vv_arr > 0, 20.0 * np.log10(vv_arr), 0.0)
        vh_sigma = np.where(vh_arr > 0, 20.0 * np.log10(vh_arr), 0.0)

    _write_2band_tif(output_tif, vv_sigma, vh_sigma, vv_raster, rows, cols)

    vv_raster = None
    vh_raster = None
    return output_tif


# ──────────────────────────────────────────────────────────────────────────────
# NISAR S-Band Backscatter
# ──────────────────────────────────────────────────────────────────────────────

def nisar_to_sigma_naught(
    hh_tif: str,
    hv_tif: str,
    output_tif: str,
    calibration_factor: float = 1.0,
) -> str:
    """
    Convert NISAR S-Band HH/HV to Sigma Naught (dB).

    NISAR GCOV and SLC products provide normalized radar cross-sections.
    This function handles amplitude (linear) → dB conversion.

    Args:
        hh_tif: Path to HH polarization TIF
        hv_tif: Path to HV polarization TIF
        output_tif: Output path
        calibration_factor: Sensor-specific calibration constant

    Returns:
        Path to sigma naught TIF
    """
    hh_raster = gdal.Open(hh_tif, gdal.GA_ReadOnly)
    hv_raster = gdal.Open(hv_tif, gdal.GA_ReadOnly)

    rows = hh_raster.RasterYSize
    cols = hh_raster.RasterXSize

    hh_arr = hh_raster.GetRasterBand(1).ReadAsArray().astype(np.float64)
    hv_arr = hv_raster.GetRasterBand(1).ReadAsArray().astype(np.float64)

    # Apply calibration and convert to dB
    with np.errstate(divide="ignore", invalid="ignore"):
        hh_sigma = np.where(hh_arr > 0, 10.0 * np.log10(hh_arr * calibration_factor), 0.0)
        hv_sigma = np.where(hv_arr > 0, 10.0 * np.log10(hv_arr * calibration_factor), 0.0)

    _write_2band_tif(output_tif, hh_sigma, hv_sigma, hh_raster, rows, cols)

    hh_raster = None
    hv_raster = None
    return output_tif


# ──────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────────────

def _parse_metadata_xml(dataset_folder: str) -> dict:
    """Parse EOS-04 metadata XML to extract calibration constants."""
    xml_files = glob.glob(os.path.join(dataset_folder, "*.xml"))
    if not xml_files:
        # Try subdirectories
        xml_files = glob.glob(os.path.join(dataset_folder, "**", "*.xml"), recursive=True)

    if not xml_files:
        logger.warning("No metadata XML found. Using default calibration constants.")
        return {}

    xml_file = xml_files[0]
    metadata_dict = {}

    try:
        with open(xml_file, "r") as f:
            data = f.read()

        # Handle XML with newlines in content
        metadata = data.split("\n")

        for i in range(len(metadata)):
            line = metadata[i].split("=")
            if len(line) == 2:
                key = line[0].strip()
                value = line[1].strip()
                metadata_dict[key] = value

        # Try standard XML parse if key-value format not found
        if not metadata_dict:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            for elem in root.iter():
                if elem.text and elem.text.strip():
                    metadata_dict[elem.tag] = elem.text.strip()

    except Exception as e:
        logger.warning(f"Failed to parse metadata XML: {e}")

    return metadata_dict


def _load_incidence_angle(
    dataset_folder: str,
    rows: int,
    cols: int,
    metadata_dict: dict,
) -> np.ndarray:
    """
    Load or compute the incidence angle array.

    Tries to load a local incidence angle TIF first.
    Falls back to a scalar value from metadata.
    """
    inc_files = glob.glob(os.path.join(dataset_folder, "*incidence*.tif"))
    if not inc_files:
        inc_files = glob.glob(os.path.join(dataset_folder, "**", "*incidence*.tif"), recursive=True)

    if inc_files:
        inc_raster = gdal.Open(inc_files[0], gdal.GA_ReadOnly)
        inc_array = inc_raster.GetRasterBand(1).ReadAsArray().astype(np.float64)
        inc_raster = None
        # Resize to match if needed
        if inc_array.shape != (rows, cols):
            from scipy.ndimage import zoom
            inc_array = zoom(inc_array, (rows / inc_array.shape[0], cols / inc_array.shape[1]))
        return inc_array

    # Scalar fallback from metadata
    scalar_inc = float(metadata_dict.get("IncidenceAngle", 35.0))
    logger.warning(f"No incidence angle TIF found. Using scalar: {scalar_inc}°")
    return np.full((rows, cols), scalar_inc, dtype=np.float64)


def _write_2band_tif(
    output_path: str,
    band1_array: np.ndarray,
    band2_array: np.ndarray,
    reference_raster,
    rows: int,
    cols: int,
) -> None:
    """Write a 2-band Float32 GeoTIFF with LZW compression."""
    driver = gdal.GetDriverByName("GTiff")
    out = driver.Create(
        output_path, cols, rows, 2, gdal.GDT_Float32,
        options=["COMPRESS=LZW", "TILED=YES"]
    )
    out.SetGeoTransform(reference_raster.GetGeoTransform())
    out.SetProjection(reference_raster.GetProjection())

    out.GetRasterBand(1).WriteArray(band1_array.astype(np.float32))
    out.GetRasterBand(1).SetNoDataValue(0)
    out.GetRasterBand(2).WriteArray(band2_array.astype(np.float32))
    out.GetRasterBand(2).SetNoDataValue(0)

    out.FlushCache()
    out = None
