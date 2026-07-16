"""
NISAR Data Download Helper

Provides utilities for downloading or accessing NISAR S-Band data.

NISAR (NASA-ISRO SAR Mission) S-Band data (3.2 GHz):
    - Official portal: https://nisar.jpl.nasa.gov/
    - Data access: NASA Earthdata (https://search.earthdata.nasa.gov/)
    - Product types: GCOV, RSLC, GSLC, GUNW

For early/pre-launch NISAR data or simulated products:
    - UAVSAR (airborne simulator): https://uavsar.jpl.nasa.gov/
    - NISAR-SIM: Simulated NISAR products

This script provides:
    1. NASA Earthdata CMR API search and download
    2. UAVSAR download for NISAR simulation
    3. Data format conversion utilities
"""

import os
import sys
import json
import requests
import argparse
import logging
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlencode

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# NISAR / Earthdata endpoints
EARTHDATA_BASE = "https://cmr.earthdata.nasa.gov"
UAVSAR_BASE = "https://uavsar.jpl.nasa.gov"

# NASA Earthdata credential env vars
EARTHDATA_USER_ENV = "NASA_EARTHDATA_USER"
EARTHDATA_PASS_ENV = "NASA_EARTHDATA_PASSWORD"


def search_nisar_earthdata(
    bounding_box: tuple,
    start_date: str,
    end_date: str,
    product_short_name: str = "NISAR_L2_GCOV_001",
    max_results: int = 50,
) -> List[dict]:
    """
    Search for NISAR products on NASA Earthdata CMR.

    Args:
        bounding_box: (west, south, east, north) in decimal degrees
        start_date: ISO8601 date string (YYYY-MM-DD)
        end_date: ISO8601 date string
        product_short_name: NISAR product short name
        max_results: Maximum number of results

    Returns:
        List of product metadata dicts
    """
    params = {
        "short_name": product_short_name,
        "bounding_box": ",".join(str(x) for x in bounding_box),
        "temporal": f"{start_date}T00:00:00Z,{end_date}T23:59:59Z",
        "page_size": max_results,
        "format": "json",
    }

    url = f"{EARTHDATA_BASE}/search/granules.json?{urlencode(params)}"
    logger.info(f"Searching NISAR data: {url}")

    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        logger.warning(f"Search failed: {response.status_code} — {response.text[:200]}")
        return []

    data = response.json()
    entries = data.get("feed", {}).get("entry", [])
    logger.info(f"Found {len(entries)} NISAR granules")
    return entries


def download_earthdata_granule(
    granule: dict,
    output_dir: str,
    username: str,
    password: str,
) -> Optional[str]:
    """
    Download a single NISAR granule from NASA Earthdata.

    Args:
        granule: Granule metadata dict from CMR search
        output_dir: Local download directory
        username: NASA Earthdata username
        password: NASA Earthdata password

    Returns:
        Path to downloaded file, or None on failure
    """
    os.makedirs(output_dir, exist_ok=True)

    # Find download URL
    links = granule.get("links", [])
    download_url = None
    for link in links:
        if link.get("rel", "") == "http://esipfed.org/ns/fedsearch/1.1/data#":
            download_url = link["href"]
            break

    if not download_url:
        logger.warning(f"No download URL for granule: {granule.get('id')}")
        return None

    filename = os.path.basename(download_url.split("?")[0])
    output_path = os.path.join(output_dir, filename)

    if os.path.exists(output_path):
        logger.info(f"Already downloaded: {output_path}")
        return output_path

    logger.info(f"Downloading: {filename}")

    session = requests.Session()
    session.auth = (username, password)

    response = session.get(download_url, stream=True, timeout=300)
    if response.status_code == 200:
        total = int(response.headers.get("content-length", 0))
        downloaded = 0

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)

        logger.info(f"Downloaded: {output_path} ({downloaded / 1e6:.1f} MB)")
        return output_path
    else:
        logger.error(f"Download failed: {response.status_code}")
        return None


def download_uavsar_nisar_sim(
    project: str,
    output_dir: str,
    flight_lines: Optional[List[str]] = None,
) -> List[str]:
    """
    Download UAVSAR data for NISAR simulation/proxy data.

    UAVSAR L-Band (1.26 GHz) is often used as a NISAR proxy before
    S-Band data is available.

    Args:
        project: UAVSAR project name
        output_dir: Download directory
        flight_lines: Specific flight line IDs to download

    Returns:
        List of downloaded file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    url = f"{UAVSAR_BASE}/cgi-bin/data.pl?project={project}"

    logger.info(f"UAVSAR download URL: {url}")
    logger.info("Note: UAVSAR data requires manual download from https://uavsar.jpl.nasa.gov/")
    logger.info(f"Please download data to: {output_dir}")

    return []


def create_nisar_proxy_from_sentinel1(
    s1_vv_tif: str,
    s1_vh_tif: str,
    output_hh: str,
    output_hv: str,
    frequency_factor: float = 0.95,
) -> None:
    """
    Create a NISAR S-Band proxy from Sentinel-1 C-Band data.

    Since NISAR S-Band (3.2 GHz) is close to C-Band (5.4 GHz),
    we can approximate S-Band by applying a frequency-dependent
    scaling to C-Band backscatter.

    Note: This is a rough approximation for development/testing.
    Real NISAR S-Band data behaves differently over water bodies
    due to Bragg resonance frequency dependence.

    Scale factor: σ⁰_S ≈ σ⁰_C × (f_C/f_S)^α  where α ≈ 1.0

    Args:
        s1_vv_tif: Sentinel-1 VV band (used as HH proxy)
        s1_vh_tif: Sentinel-1 VH band (used as HV proxy)
        output_hh: Output NISAR HH proxy path
        output_hv: Output NISAR HV proxy path
        frequency_factor: Scaling factor (C→S frequency ratio)
    """
    try:
        from osgeo import gdal
        import numpy as np
    except ImportError:
        logger.error("GDAL/numpy required for proxy creation")
        return

    logger.info("Creating NISAR S-Band proxy from Sentinel-1...")

    for in_tif, out_tif in [(s1_vv_tif, output_hh), (s1_vh_tif, output_hv)]:
        raster = gdal.Open(in_tif, gdal.GA_ReadOnly)
        arr = raster.GetRasterBand(1).ReadAsArray().astype(np.float32)

        # Apply frequency scaling (dB shift)
        # σ⁰_S (dB) = σ⁰_C (dB) + 10*log10(frequency_factor)
        import math
        db_shift = 10 * math.log10(frequency_factor)
        arr_sband = arr + db_shift

        driver = gdal.GetDriverByName("GTiff")
        out = driver.Create(out_tif, raster.RasterXSize, raster.RasterYSize,
                            1, gdal.GDT_Float32, options=["COMPRESS=LZW"])
        out.SetGeoTransform(raster.GetGeoTransform())
        out.SetProjection(raster.GetProjection())
        out.GetRasterBand(1).WriteArray(arr_sband)
        out.GetRasterBand(1).SetNoDataValue(0)
        out.FlushCache()
        out = None
        raster = None

    logger.info(f"S-Band proxy created: {output_hh}, {output_hv}")


def main():
    parser = argparse.ArgumentParser(description="NISAR data download utilities")
    subparsers = parser.add_subparsers(dest="command")

    # Search command
    search_parser = subparsers.add_parser("search", help="Search NISAR data on Earthdata")
    search_parser.add_argument("--bbox", type=float, nargs=4,
                               metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                               required=True)
    search_parser.add_argument("--start", type=str, required=True)
    search_parser.add_argument("--end", type=str, required=True)
    search_parser.add_argument("--output", type=str, default="nisar_granules.json")

    # Download command
    dl_parser = subparsers.add_parser("download", help="Download NISAR granules")
    dl_parser.add_argument("--granules_json", type=str, required=True)
    dl_parser.add_argument("--output_dir", type=str, default="data/raw/sband/nisar")
    dl_parser.add_argument("--username", type=str,
                           default=os.environ.get(EARTHDATA_USER_ENV))
    dl_parser.add_argument("--password", type=str,
                           default=os.environ.get(EARTHDATA_PASS_ENV))

    # Proxy command
    proxy_parser = subparsers.add_parser("proxy", help="Create S-Band proxy from Sentinel-1")
    proxy_parser.add_argument("--vv", type=str, required=True, help="VV TIF path")
    proxy_parser.add_argument("--vh", type=str, required=True, help="VH TIF path")
    proxy_parser.add_argument("--output_dir", type=str, default="data/raw/sband/proxy")

    args = parser.parse_args()

    if args.command == "search":
        granules = search_nisar_earthdata(
            bounding_box=tuple(args.bbox),
            start_date=args.start,
            end_date=args.end,
        )
        with open(args.output, "w") as f:
            json.dump(granules, f, indent=2)
        logger.info(f"Results saved: {args.output}")

    elif args.command == "download":
        with open(args.granules_json, "r") as f:
            granules = json.load(f)
        for g in granules:
            download_earthdata_granule(g, args.output_dir, args.username, args.password)

    elif args.command == "proxy":
        os.makedirs(args.output_dir, exist_ok=True)
        create_nisar_proxy_from_sentinel1(
            args.vv, args.vh,
            os.path.join(args.output_dir, "nisar_HH_proxy.tif"),
            os.path.join(args.output_dir, "nisar_HV_proxy.tif"),
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
