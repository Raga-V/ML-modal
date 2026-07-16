"""
Patch Stitching — Gaussian-Weighted Blending

Combines overlapping prediction patches into a seamless full-scene output.
Uses Gaussian weighting so patch edges contribute less than centers,
eliminating visible seams in the final water mask.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from typing import Tuple
import logging

logger = logging.getLogger(__name__)


class GaussianStitcher:
    """
    Stitch overlapping prediction patches using Gaussian weighting.

    For each pixel position, maintains a weighted sum of probability maps
    and a weight accumulator. Final result = weighted_sum / weight_sum.

    This produces smooth, seam-free segmentation maps from overlapping patches.
    """

    def __init__(
        self,
        output_shape: Tuple[int, int],
        num_classes: int = 2,
        patch_size: int = 1024,
        sigma_factor: float = 4.0,
    ):
        """
        Args:
            output_shape: (H, W) of the full padded scene
            num_classes: Number of segmentation classes
            patch_size: Size of each prediction patch
            sigma_factor: Gaussian sigma = patch_size / sigma_factor
        """
        self.output_shape = output_shape
        self.num_classes = num_classes
        self.patch_size = patch_size

        H, W = output_shape
        self.accumulated_probs = np.zeros((num_classes, H, W), dtype=np.float64)
        self.weight_map = np.zeros((H, W), dtype=np.float64)

        # Precompute Gaussian kernel for a single patch
        self.gaussian_kernel = self._make_gaussian_kernel(patch_size, sigma_factor)

    def _make_gaussian_kernel(self, size: int, sigma_factor: float) -> np.ndarray:
        """Create a 2D Gaussian weight kernel for a patch."""
        sigma = size / sigma_factor
        kernel = np.zeros((size, size), dtype=np.float64)
        center = size // 2
        kernel[center, center] = 1.0
        kernel = gaussian_filter(kernel, sigma=sigma)
        kernel /= kernel.max()  # Normalize to [0, 1]
        return kernel

    def add_patch(
        self,
        patch_probs: np.ndarray,
        row_start: int,
        col_start: int,
    ) -> None:
        """
        Add a prediction patch to the accumulated result.

        Args:
            patch_probs: (num_classes, H, W) probability map for this patch
            row_start: Row offset of this patch in the full scene
            col_start: Column offset of this patch in the full scene
        """
        ps = self.patch_size
        row_end = row_start + ps
        col_end = col_start + ps

        # Clip to scene bounds
        actual_h = min(row_end, self.output_shape[0]) - row_start
        actual_w = min(col_end, self.output_shape[1]) - col_start

        # Accumulate weighted probabilities
        weight = self.gaussian_kernel[:actual_h, :actual_w]

        self.accumulated_probs[:, row_start:row_start + actual_h, col_start:col_start + actual_w] += (
            patch_probs[:, :actual_h, :actual_w] * weight[np.newaxis, :, :]
        )
        self.weight_map[row_start:row_start + actual_h, col_start:col_start + actual_w] += weight

    def get_result(self) -> np.ndarray:
        """
        Get final probability map after all patches have been added.

        Returns:
            (num_classes, H, W) normalized probability map
        """
        # Avoid division by zero
        weight = np.maximum(self.weight_map, 1e-10)
        result = self.accumulated_probs / weight[np.newaxis, :, :]
        return result.astype(np.float32)

    def get_prediction(self) -> np.ndarray:
        """
        Get the final argmax prediction.

        Returns:
            (H, W) integer prediction map
        """
        probs = self.get_result()
        return probs.argmax(axis=0).astype(np.uint8)

    def reset(self) -> None:
        """Reset accumulated results for re-use."""
        self.accumulated_probs[:] = 0
        self.weight_map[:] = 0


class SimpleStitcher:
    """
    Simple averaging stitcher (no Gaussian weighting).
    Faster but may show seam artifacts at patch boundaries.
    """

    def __init__(self, output_shape: Tuple[int, int], num_classes: int = 2):
        H, W = output_shape
        self.accumulated = np.zeros((num_classes, H, W), dtype=np.float64)
        self.count = np.zeros((H, W), dtype=np.int32)
        self.output_shape = output_shape
        self.num_classes = num_classes

    def add_patch(
        self,
        patch_probs: np.ndarray,
        row_start: int,
        col_start: int,
        patch_size: int = None,
    ) -> None:
        h, w = patch_probs.shape[1], patch_probs.shape[2]
        row_end = min(row_start + h, self.output_shape[0])
        col_end = min(col_start + w, self.output_shape[1])
        actual_h = row_end - row_start
        actual_w = col_end - col_start

        self.accumulated[:, row_start:row_end, col_start:col_end] += (
            patch_probs[:, :actual_h, :actual_w]
        )
        self.count[row_start:row_end, col_start:col_end] += 1

    def get_result(self) -> np.ndarray:
        count = np.maximum(self.count, 1)
        return (self.accumulated / count[np.newaxis, :, :]).astype(np.float32)

    def get_prediction(self) -> np.ndarray:
        return self.get_result().argmax(axis=0).astype(np.uint8)
