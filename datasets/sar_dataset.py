"""
SAR Dataset — PyTorch Dataset for SAR patch loading and training

Supports:
    - Loading preprocessed 1024×1024 SAR patches (GeoTIFF or numpy)
    - Binary water segmentation masks
    - Per-scene normalization (pre-applied or on-the-fly)
    - Stratified sampling (from paper: 100 validation samples)
    - Manifest-based loading (JSON with image/mask path pairs)
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from osgeo import gdal
from typing import Optional, List, Tuple, Dict
import logging

gdal.UseExceptions()
logger = logging.getLogger(__name__)


class SARWaterDataset(Dataset):
    """
    Dataset for SAR water body segmentation.

    Loads 2-channel SAR patches (HH, HV) and binary water masks.
    Assumes patches are already preprocessed (noise-filtered, backscatter
    converted, and normalized to [0, 1]).

    Args:
        manifest_path: Path to JSON manifest with [{image, mask}] entries
        split_file: Path to text file listing scene/patch IDs for this split
        transform: Augmentation pipeline (albumentations)
        patch_size: Expected patch size (for validation)
        ignore_index: Mask value to ignore in loss (255)
        return_path: If True, return file path along with data (for debugging)
    """

    def __init__(
        self,
        manifest_path: str,
        split_file: Optional[str] = None,
        transform=None,
        patch_size: int = 1024,
        ignore_index: int = 255,
        return_path: bool = False,
        cache_in_memory: bool = False,
    ):
        self.transform = transform
        self.patch_size = patch_size
        self.ignore_index = ignore_index
        self.return_path = return_path
        self.cache = {}
        self.cache_in_memory = cache_in_memory

        # Load manifest
        with open(manifest_path, "r") as f:
            all_entries = json.load(f)

        # Filter by split file if provided
        if split_file is not None and os.path.exists(split_file):
            with open(split_file, "r") as f:
                valid_ids = set(line.strip() for line in f if line.strip())
            self.entries = [
                e for e in all_entries
                if self._get_patch_id(e["image"]) in valid_ids
            ]
            logger.info(f"Filtered dataset to {len(self.entries)} patches from {split_file}")
        else:
            self.entries = all_entries

        if len(self.entries) == 0:
            raise ValueError(f"No patches found! Check manifest: {manifest_path}")

        logger.info(f"Dataset loaded: {len(self.entries)} patches")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict:
        entry = self.entries[idx]
        img_path = entry["image"]
        mask_path = entry.get("mask")

        # ── Load image ──────────────────────────────────────────────────────
        if img_path in self.cache:
            image = self.cache[img_path].copy()
        else:
            image = self._load_tif(img_path, dtype=np.float32)
            if self.cache_in_memory:
                self.cache[img_path] = image.copy()

        # image: (C, H, W) float32 in [0, 1]

        # ── Load mask ───────────────────────────────────────────────────────
        mask = None
        if mask_path is not None and os.path.exists(str(mask_path)):
            if mask_path in self.cache:
                mask = self.cache[mask_path].copy()
            else:
                mask = self._load_tif(mask_path, dtype=np.uint8)[0]  # (H, W)
                if self.cache_in_memory:
                    self.cache[mask_path] = mask.copy()
        else:
            # No mask — return ignore-filled mask (for unlabeled distillation)
            mask = np.full(
                (image.shape[1], image.shape[2]), self.ignore_index, dtype=np.uint8
            )

        # ── Resize if needed ────────────────────────────────────────────────
        if image.shape[1] != self.patch_size or image.shape[2] != self.patch_size:
            image, mask = self._resize_patch(image, mask, self.patch_size)

        # ── Augmentation (albumentations format: HWC) ───────────────────────
        if self.transform is not None:
            image_hwc = image.transpose(1, 2, 0)  # (H, W, C)
            augmented = self.transform(image=image_hwc, mask=mask)
            image_hwc = augmented["image"]
            mask = augmented["mask"]
            image = image_hwc.transpose(2, 0, 1)  # (C, H, W)

        # ── Convert to tensors ──────────────────────────────────────────────
        image_tensor = torch.from_numpy(image.copy()).float()  # (C, H, W)
        mask_tensor = torch.from_numpy(mask.copy()).long()     # (H, W)

        result = {
            "pixel_values": image_tensor,
            "labels": mask_tensor,
        }

        if self.return_path:
            result["image_path"] = img_path
            result["mask_path"] = str(mask_path) if mask_path else ""

        return result

    def _load_tif(self, path: str, dtype=np.float32) -> np.ndarray:
        """Load a GeoTIFF as numpy array (C, H, W)."""
        raster = gdal.Open(path, gdal.GA_ReadOnly)
        if raster is None:
            raise RuntimeError(f"Cannot open: {path}")
        n_bands = raster.RasterCount
        arrays = [
            raster.GetRasterBand(b + 1).ReadAsArray().astype(dtype)
            for b in range(n_bands)
        ]
        raster = None
        return np.stack(arrays, axis=0)

    def _resize_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        target_size: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resize image and mask to target_size × target_size."""
        import cv2
        C = image.shape[0]
        resized_bands = [
            cv2.resize(image[c], (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            for c in range(C)
        ]
        image = np.stack(resized_bands, axis=0)
        mask = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
        return image, mask

    @staticmethod
    def _get_patch_id(path: str) -> str:
        """Extract patch ID from file path (stem without extension)."""
        return os.path.splitext(os.path.basename(path))[0]

    def get_water_ratio(self) -> float:
        """Compute fraction of patches containing water (for stratified sampling)."""
        water_count = 0
        for entry in self.entries:
            mask_path = entry.get("mask")
            if mask_path and os.path.exists(str(mask_path)):
                mask = self._load_tif(mask_path, dtype=np.uint8)[0]
                if (mask == 1).any():
                    water_count += 1
        return water_count / len(self.entries)


def build_dataloader(
    manifest_path: str,
    split_file: Optional[str] = None,
    transform=None,
    batch_size: int = 4,
    num_workers: int = 8,
    shuffle: bool = True,
    pin_memory: bool = True,
    patch_size: int = 1024,
    ignore_index: int = 255,
    drop_last: bool = True,
    stratified: bool = False,
) -> DataLoader:
    """
    Build a DataLoader for SAR training.

    Args:
        manifest_path: JSON manifest path
        split_file: Text file with valid patch IDs for this split
        transform: Augmentation transform
        batch_size: Batch size (paper: 4 per GPU)
        num_workers: DataLoader workers
        shuffle: Shuffle dataset (True for train)
        pin_memory: Pin memory for CUDA
        patch_size: Expected patch size
        ignore_index: Mask ignore value
        drop_last: Drop incomplete last batch (paper: True)
        stratified: Use stratified water sampling (paper: val uses 100 samples)

    Returns:
        PyTorch DataLoader
    """
    dataset = SARWaterDataset(
        manifest_path=manifest_path,
        split_file=split_file,
        transform=transform,
        patch_size=patch_size,
        ignore_index=ignore_index,
    )

    sampler = None
    if stratified:
        # Stratified sampling: balance water vs non-water patches
        weights = _compute_sample_weights(dataset)
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=min(len(dataset), 100),  # Paper: 100 val samples
            replacement=False,
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
    )


def _compute_sample_weights(dataset: SARWaterDataset) -> List[float]:
    """Compute per-sample weights for stratified sampling."""
    weights = []
    for entry in dataset.entries:
        mask_path = entry.get("mask")
        if mask_path and os.path.exists(str(mask_path)):
            raster = gdal.Open(mask_path, gdal.GA_ReadOnly)
            arr = raster.GetRasterBand(1).ReadAsArray()
            raster = None
            water_ratio = (arr == 1).sum() / max((arr != 255).sum(), 1)
            # Higher weight for patches with more water (class imbalance)
            weight = 1.0 + water_ratio * 2.0
        else:
            weight = 1.0
        weights.append(weight)
    return weights
