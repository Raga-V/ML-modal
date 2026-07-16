"""
SAR-Specific Augmentation Pipeline

Augmentations designed for SAR imagery:
    - Geometric: flips, 90° rotations (preserve SAR statistics)
    - Intensity: brightness/contrast jitter (simulate different SAR acquisition conditions)
    - Noise: multiplicative speckle noise (SAR-realistic)
    - Cutout: randomly mask patches (robustness)

Note: Elastic deformations NOT used (paper: preserve geometric integrity).
Uses albumentations library for fast augmentation.
"""

import numpy as np
import albumentations as A
from albumentations.core.transforms_interface import ImageOnlyTransform
from typing import Optional
import cv2


class SpeckleNoise(ImageOnlyTransform):
    """
    Add multiplicative speckle noise to simulate SAR coherent imaging.

    SAR speckle is multiplicative: I_noisy = I * n
    where n ~ Gamma distribution (L-look SAR: L=1 for SLC, L>1 for GRD)
    """

    def __init__(
        self,
        looks: int = 1,
        sigma: float = 0.1,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.looks = looks
        self.sigma = sigma

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        """Apply multiplicative Gaussian noise."""
        noise = np.random.normal(1.0, self.sigma, img.shape).astype(np.float32)
        noisy = img * noise
        return np.clip(noisy, 0.0, 1.0).astype(np.float32)

    def get_transform_init_args_names(self):
        return ("looks", "sigma")


class SARIntensityJitter(ImageOnlyTransform):
    """
    SAR-specific intensity jitter to simulate different acquisition conditions
    (incidence angle variations, moisture changes, etc.).
    """

    def __init__(self, brightness: float = 0.2, p: float = 0.5):
        super().__init__(p=p)
        self.brightness = brightness

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        factor = np.random.uniform(1.0 - self.brightness, 1.0 + self.brightness)
        return np.clip(img * factor, 0.0, 1.0).astype(np.float32)

    def get_transform_init_args_names(self):
        return ("brightness",)


def get_train_transform(
    patch_size: int = 1024,
    random_flip_h: float = 0.5,
    random_flip_v: float = 0.25,
    random_rotate_90: float = 0.5,
    brightness: float = 0.2,
    speckle_noise: float = 0.1,
    cutout_prob: float = 0.1,
    cutout_max_holes: int = 2,
    cutout_max_size: int = 128,
) -> A.Compose:
    """
    Training augmentation pipeline for SAR water segmentation.

    Args:
        patch_size: Input patch size (for CoarseDropout sizing)
        random_flip_h: Probability for horizontal flip
        random_flip_v: Probability for vertical flip
        random_rotate_90: Probability for random 90° rotation
        brightness: Intensity jitter magnitude
        speckle_noise: Speckle noise sigma
        cutout_prob: Probability of applying cutout
        cutout_max_holes: Maximum cutout regions
        cutout_max_size: Maximum size of each cutout hole

    Returns:
        albumentations.Compose pipeline
    """
    transforms = [
        # Geometric augmentations (preserves SAR statistics)
        A.HorizontalFlip(p=random_flip_h),
        A.VerticalFlip(p=random_flip_v),
        A.RandomRotate90(p=random_rotate_90),

        # SAR-specific intensity augmentation
        SARIntensityJitter(brightness=brightness, p=0.5),
        SpeckleNoise(sigma=speckle_noise, p=0.3),

        # Cutout (improves robustness to missing data)
        A.CoarseDropout(
            max_holes=cutout_max_holes,
            max_height=cutout_max_size,
            max_width=cutout_max_size,
            min_holes=1,
            min_height=32,
            min_width=32,
            fill_value=0,
            mask_fill_value=255,  # Mark cutout pixels as ignore
            p=cutout_prob,
        ),

        # Shift/Scale/Rotate (small amounts, avoid warping SAR geometry)
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=cv2.BORDER_REFLECT,
            p=0.2,
        ),
    ]

    return A.Compose(
        transforms,
        additional_targets={"mask": "mask"},
        is_check_shapes=False,
    )


def get_val_transform() -> A.Compose:
    """
    Validation/test transform — no augmentation, just ensure float32.
    """
    return A.Compose(
        [],
        additional_targets={"mask": "mask"},
        is_check_shapes=False,
    )


def get_inference_transform() -> A.Compose:
    """Transform for inference (identity — preprocessing done separately)."""
    return get_val_transform()
