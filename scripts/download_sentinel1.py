"""
Sentinel-1 Data Downloader via Copernicus Open Access Hub API

Downloads Sentinel-1 GRD scenes for C-Band SAR teacher model training.
Uses sentinelsat library.

Requires:
    pip install sentinelsat
    COPERNICUS_USER and COPERNICUS_PASSWORD environment variables

Usage:
    python scripts/download_sentinel1.py \\
        --aoi data/aoi/india_aoi.geojson \\
        --start 2022-01-01 \\
        --end 2023-12-31 \\
        --output data/raw/cband/sentinel1 \\
        --max_cloud 20
"""

import os
import sys
import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def download_sentinel1(
    username: str,
    password: str,
    aoi_geojson: str,
    start_date: str,
    end_date: str,
    output_dir: str,
    product_type: str = "GRD",
    beam_mode: str = "IW",
    polarization: str = "VV VH",
    max_results: int = 100,
) -> None:
    """
    Download Sentinel-1 scenes from Copernicus Open Access Hub.

    Args:
        username: Copernicus username
        password: Copernicus password
        aoi_geojson: Path to AOI GeoJSON or WKT polygon string
        start_date: Start date (YYYYMMDD)
        end_date: End date (YYYYMMDD)
        output_dir: Download directory
        product_type: GRD or SLC
        beam_mode: IW (Interferometric Wide) or EW (Extra Wide)
        polarization: VV VH or HH HV
        max_results: Maximum scenes to download
    """
    try:
        from sentinelsat import SentinelAPI, read_geojson, geojson_to_wkt
    except ImportError:
        logger.error("sentinelsat not installed. Run: pip install sentinelsat")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    api = SentinelAPI(
        user=username,
        password=password,
        api_url="https://apihub.copernicus.eu/apihub",
    )
    logger.info("Connected to Copernicus Open Access Hub")

    # Parse AOI
    if aoi_geojson.endswith(".geojson") or aoi_geojson.endswith(".json"):
        footprint = geojson_to_wkt(read_geojson(aoi_geojson))
    else:
        footprint = aoi_geojson  # Assume WKT

    # Query
    logger.info(f"Querying S1 scenes: {start_date} to {end_date}")
    products = api.query(
        footprint,
        date=(start_date, end_date),
        platformname="Sentinel-1",
        producttype=product_type,
        sensoroperationalmode=beam_mode,
        polarisationmode=polarization,
    )

    logger.info(f"Found {len(products)} scenes")
    if len(products) == 0:
        logger.warning("No products found. Check AOI and date range.")
        return

    # Limit results
    if len(products) > max_results:
        product_ids = list(products.keys())[:max_results]
        products = {k: products[k] for k in product_ids}
        logger.info(f"Limited to {max_results} scenes")

    # Download
    logger.info(f"Downloading {len(products)} scenes to {output_dir}")
    api.download_all(products, directory_path=output_dir)
    logger.info("Download complete!")

    # List downloaded files
    downloaded = list(Path(output_dir).glob("*.SAFE"))
    logger.info(f"Downloaded {len(downloaded)} .SAFE scenes")


def main():
    parser = argparse.ArgumentParser(description="Download Sentinel-1 scenes")
    parser.add_argument("--username", type=str,
                        default=os.environ.get("COPERNICUS_USER"))
    parser.add_argument("--password", type=str,
                        default=os.environ.get("COPERNICUS_PASSWORD"))
    parser.add_argument("--aoi", type=str, required=True,
                        help="AOI GeoJSON file or WKT polygon")
    parser.add_argument("--start", type=str, required=True, help="Start date YYYYMMDD")
    parser.add_argument("--end", type=str, required=True, help="End date YYYYMMDD")
    parser.add_argument("--output", type=str, default="data/raw/cband/sentinel1")
    parser.add_argument("--product_type", type=str, default="GRD")
    parser.add_argument("--beam_mode", type=str, default="IW")
    parser.add_argument("--polarization", type=str, default="VV VH")
    parser.add_argument("--max_results", type=int, default=100)
    args = parser.parse_args()

    if not args.username or not args.password:
        logger.error(
            "Copernicus credentials required. Set COPERNICUS_USER and COPERNICUS_PASSWORD "
            "environment variables or pass --username/--password."
        )
        sys.exit(1)

    download_sentinel1(
        username=args.username,
        password=args.password,
        aoi_geojson=args.aoi,
        start_date=args.start,
        end_date=args.end,
        output_dir=args.output,
        product_type=args.product_type,
        beam_mode=args.beam_mode,
        polarization=args.polarization,
        max_results=args.max_results,
    )


if __name__ == "__main__":
    main()
