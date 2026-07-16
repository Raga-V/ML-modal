"""
Segmentation Metrics for Water Body Extraction

Implements all metrics from Table 2 of the reference paper:
    - Water IoU (primary metric for best model selection)
    - Mean IoU (across both classes)
    - Producer's Accuracy (Recall) — per paper
    - User's Accuracy (Precision) — per paper
    - Overall Accuracy (OA)
    - Pixel Accuracy

All metrics computed from confusion matrix for efficiency.
"""

import numpy as np
import torch
from typing import Dict, Optional, List
import logging

logger = logging.getLogger(__name__)


class SegmentationMetrics:
    """
    Streaming metrics calculator for water body segmentation.

    Accumulates confusion matrix across batches, then computes all metrics.
    This mirrors the evaluation strategy from the reference paper.
    """

    def __init__(
        self,
        num_classes: int = 2,
        ignore_index: int = 255,
        class_names: Optional[List[str]] = None,
    ):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self._confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        """Reset confusion matrix for new evaluation epoch."""
        self._confusion_matrix = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """
        Update confusion matrix with a batch.

        Args:
            predictions: (B, H, W) integer predictions
            targets: (B, H, W) integer ground truth (ignore_index excluded)
        """
        pred_np = predictions.cpu().numpy().flatten()
        target_np = targets.cpu().numpy().flatten()

        # Exclude ignore pixels
        valid_mask = target_np != self.ignore_index
        pred_np = pred_np[valid_mask]
        target_np = target_np[valid_mask]

        # Update confusion matrix
        np.add.at(
            self._confusion_matrix,
            (target_np.astype(int), pred_np.astype(int)),
            1,
        )

    def update_numpy(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        """Update from numpy arrays."""
        pred_t = torch.from_numpy(predictions)
        target_t = torch.from_numpy(targets)
        self.update(pred_t, target_t)

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated confusion matrix.

        Returns:
            Dict with all metric values matching paper Table 2:
                - water_iou: IoU for water class (primary metric)
                - mean_iou: Mean IoU across classes
                - overall_accuracy: Pixel-level OA
                - recall: Producer's accuracy (water class recall)
                - precision: User's accuracy (water class precision)
                - pixel_accuracy: Same as overall_accuracy
                - f1_score: F1 for water class
        """
        cm = self._confusion_matrix.astype(np.float64)
        n = self.num_classes

        # ── Per-class IoU ─────────────────────────────────────────────────
        iou_per_class = []
        for c in range(n):
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp   # False Negatives
            fp = cm[:, c].sum() - tp   # False Positives
            denom = tp + fn + fp
            iou = tp / denom if denom > 0 else 0.0
            iou_per_class.append(iou)

        water_iou = iou_per_class[1]  # Class 1 = Water
        mean_iou = np.mean(iou_per_class)

        # ── Overall Accuracy ───────────────────────────────────────────────
        total = cm.sum()
        correct = np.diag(cm).sum()
        overall_accuracy = correct / total if total > 0 else 0.0

        # ── Water Class: Recall (Producer's Accuracy) ──────────────────────
        # TP_water / (TP_water + FN_water) = fraction of actual water correctly predicted
        water_tp = cm[1, 1]
        water_fn = cm[1, 0]  # Actual water predicted as non-water
        recall = water_tp / (water_tp + water_fn) if (water_tp + water_fn) > 0 else 0.0

        # ── Water Class: Precision (User's Accuracy) ───────────────────────
        # TP_water / (TP_water + FP_water) = fraction of predicted water that is actually water
        water_fp = cm[0, 1]  # Actual non-water predicted as water
        precision = water_tp / (water_tp + water_fp) if (water_tp + water_fp) > 0 else 0.0

        # ── F1 Score ───────────────────────────────────────────────────────
        f1 = (2 * precision * recall / (precision + recall)
               if (precision + recall) > 0 else 0.0)

        metrics = {
            "water_iou": float(water_iou),
            "mean_iou": float(mean_iou),
            "overall_accuracy": float(overall_accuracy),
            "pixel_accuracy": float(overall_accuracy),
            "recall": float(recall),
            "precision": float(precision),
            "f1_score": float(f1),
        }

        # Per-class IoU
        for c, name in enumerate(self.class_names):
            metrics[f"iou_{name}"] = float(iou_per_class[c])

        return metrics

    def compute_and_reset(self) -> Dict[str, float]:
        """Compute metrics then reset for next epoch."""
        metrics = self.compute()
        self.reset()
        return metrics

    def get_confusion_matrix(self) -> np.ndarray:
        """Return current confusion matrix."""
        return self._confusion_matrix.copy()

    def __repr__(self) -> str:
        m = self.compute()
        return (
            f"SegmentationMetrics("
            f"water_iou={m['water_iou']:.4f}, "
            f"mean_iou={m['mean_iou']:.4f}, "
            f"OA={m['overall_accuracy']:.4f}, "
            f"recall={m['recall']:.4f}, "
            f"precision={m['precision']:.4f})"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Functional API
# ──────────────────────────────────────────────────────────────────────────────

def compute_batch_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 2,
    ignore_index: int = 255,
) -> Dict[str, float]:
    """
    Compute metrics for a single batch (not streaming).

    Args:
        predictions: (B, H, W) integer predictions
        targets: (B, H, W) integer ground truth

    Returns:
        Dict of metric values
    """
    metric_calc = SegmentationMetrics(num_classes=num_classes, ignore_index=ignore_index)
    metric_calc.update(predictions, targets)
    return metric_calc.compute()


def compute_iou(
    pred: np.ndarray,
    target: np.ndarray,
    class_idx: int = 1,
    ignore_index: int = 255,
) -> float:
    """
    Compute IoU for a specific class.

    Args:
        pred: (H, W) integer prediction array
        target: (H, W) integer ground truth array
        class_idx: Class to compute IoU for (1=water)
        ignore_index: Value to ignore

    Returns:
        IoU value [0, 1]
    """
    valid = target != ignore_index
    pred_c = (pred == class_idx) & valid
    target_c = (target == class_idx) & valid

    intersection = (pred_c & target_c).sum()
    union = (pred_c | target_c).sum()

    return float(intersection / union) if union > 0 else 0.0


def format_metrics_table(metrics: Dict[str, float], title: str = "Metrics") -> str:
    """Format metrics as a readable table string."""
    lines = [f"\n{'=' * 50}", f"  {title}", f"{'=' * 50}"]

    key_labels = {
        "water_iou": "Water IoU",
        "mean_iou": "Mean IoU",
        "overall_accuracy": "Overall Accuracy",
        "recall": "Producer's Accuracy (Recall)",
        "precision": "User's Accuracy (Precision)",
        "f1_score": "F1 Score (Water)",
    }

    for key, label in key_labels.items():
        if key in metrics:
            lines.append(f"  {label:<35} {metrics[key]:.4f}")

    lines.append(f"{'=' * 50}")
    return "\n".join(lines)
