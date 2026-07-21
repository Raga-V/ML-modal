"""
Visualization — Segmentation Overlays and Result Plots

Generates:
    - SAR image + water mask overlay
    - Prediction vs ground truth comparison panels
    - Training history plots (loss, IoU curves)
    - Confusion matrix heatmap
    - Error analysis maps (TP/FP/FN/TN)
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import torch
from typing import Optional, List, Dict
import logging

logger = logging.getLogger(__name__)


# Color scheme for water segmentation
WATER_COLORS = {
    "TP": (0.0, 0.5, 1.0, 0.7),    # Blue — correctly detected water
    "FP": (1.0, 0.3, 0.3, 0.7),    # Red — false alarm (predicted water, not water)
    "FN": (1.0, 0.6, 0.0, 0.7),    # Orange — missed water
    "TN": (0.0, 0.0, 0.0, 0.0),    # Transparent — correct non-water
}


def plot_prediction_comparison(
    sar_image: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    title: str = "Segmentation Result",
    output_path: Optional[str] = None,
    dpi: int = 150,
) -> None:
    """
    Plot 4-panel comparison:
        (a) SAR Image (HH band)
        (b) Water Reference Mask
        (c) Model Prediction
        (d) Error Analysis (TP/FP/FN/TN)

    Mirrors Figure 3 from the reference paper.

    Args:
        sar_image: (C, H, W) or (H, W) SAR array in [0, 1]
        ground_truth: (H, W) binary mask (0=non-water, 1=water, 255=ignore)
        prediction: (H, W) binary prediction
        title: Figure title
        output_path: Save path (None to display)
    """
    if sar_image.ndim == 3:
        display_img = sar_image[0]  # HH band
    else:
        display_img = sar_image

    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor="black")
    fig.suptitle(title, color="white", fontsize=14, fontweight="bold")

    # (a) SAR Image
    axes[0].imshow(display_img, cmap="YlGn", vmin=0, vmax=1)
    axes[0].set_title("(a) SAR Image", color="white", fontsize=11)
    axes[0].axis("off")

    # (b) Water Reference Mask
    valid_mask = ground_truth != 255
    gt_display = np.where(valid_mask, ground_truth, 0).astype(np.float32)
    axes[1].imshow(gt_display, cmap=_water_cmap(), vmin=0, vmax=1)
    axes[1].set_title("(b) Water Reference Mask", color="white", fontsize=11)
    axes[1].axis("off")

    # (c) Prediction
    axes[2].imshow(prediction.astype(np.float32), cmap=_water_cmap(), vmin=0, vmax=1)
    axes[2].set_title("(c) Model Prediction", color="white", fontsize=11)
    axes[2].axis("off")

    # (d) Error Map
    error_map = _make_error_map(ground_truth, prediction)
    axes[3].imshow(error_map)
    axes[3].set_title("(d) Error Analysis", color="white", fontsize=11)
    axes[3].axis("off")

    # Legend
    legend_patches = [
        mpatches.Patch(color=WATER_COLORS["TP"][:3], label="True Positive (Water✓)"),
        mpatches.Patch(color=WATER_COLORS["FP"][:3], label="False Positive (Non-Water→Water)"),
        mpatches.Patch(color=WATER_COLORS["FN"][:3], label="False Negative (Water→Non-Water)"),
    ]
    fig.legend(
        handles=legend_patches, loc="lower center",
        ncol=3, framealpha=0.3, labelcolor="white",
        facecolor="black", fontsize=9,
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="black")
        logger.info(f"Saved: {output_path}")
    else:
        plt.show()

    plt.close(fig)


def plot_training_history(
    history: Dict[str, list],
    output_dir: str,
    prefix: str = "training",
) -> None:
    """
    Plot training history curves (loss, Water IoU, OA).

    Args:
        history: Dict with 'train' and 'val' lists of metric dicts
        output_dir: Directory to save plots
        prefix: Filename prefix
    """
    os.makedirs(output_dir, exist_ok=True)

    train_h = history.get("train", [])
    val_h = history.get("val", [])
    epochs = list(range(1, len(train_h) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor="#1a1a2e")
    fig.suptitle("Training History", color="white", fontsize=14, fontweight="bold")

    colors = {"train": "#4ecdc4", "val": "#ff6b6b"}

    def _plot_metric(ax, metric_key, title, val_key=None):
        train_vals = [d.get(metric_key, d.get(f"train_{metric_key}", 0)) for d in train_h]
        val_key = val_key or f"eval_{metric_key}"
        val_vals = [d.get(val_key, d.get(metric_key, 0)) for d in val_h]

        ax.plot(epochs, train_vals, color=colors["train"], linewidth=2, label="Train")
        ax.plot(epochs, val_vals, color=colors["val"], linewidth=2, label="Val")
        ax.set_title(title, color="white", fontsize=12)
        ax.set_xlabel("Epoch", color="lightgray")
        ax.tick_params(colors="lightgray")
        ax.set_facecolor("#16213e")
        ax.legend(framealpha=0.3, labelcolor="white")
        ax.grid(True, alpha=0.2)

        # Mark best val point
        if val_vals:
            best_idx = int(np.argmax(val_vals))
            ax.axvline(x=epochs[best_idx], color="yellow", linestyle="--", alpha=0.5, linewidth=1)
            ax.annotate(
                f"Best: {val_vals[best_idx]:.4f}",
                xy=(epochs[best_idx], val_vals[best_idx]),
                color="yellow", fontsize=9,
                xytext=(5, -15), textcoords="offset points",
            )

    _plot_metric(axes[0], "loss", "Loss")
    _plot_metric(axes[1], "water_iou", "Water IoU", val_key="eval_water_iou")
    _plot_metric(axes[2], "overall_accuracy", "Overall Accuracy", val_key="eval_overall_accuracy")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{prefix}_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    logger.info(f"Training history saved: {path}")
    plt.close(fig)


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    title: str = "Confusion Matrix",
) -> None:
    """Plot normalized confusion matrix."""
    cm_norm = confusion_matrix.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_norm, row_sums, where=row_sums != 0)

    fig, ax = plt.subplots(1, 1, figsize=(6, 5), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", color="white")
    ax.set_yticklabels(class_names, color="white")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            color = "black" if val > 0.5 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=12)

    ax.set_xlabel("Predicted", color="lightgray")
    ax.set_ylabel("True", color="lightgray")
    ax.set_title(title, color="white", fontsize=13)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    else:
        plt.show()
    plt.close(fig)


def plot_metrics_bar(
    teacher_metrics: Dict[str, float],
    student_metrics: Dict[str, float],
    output_path: Optional[str] = None,
) -> None:
    """Side-by-side bar plot comparing teacher and student metrics."""
    keys = ["water_iou", "mean_iou", "overall_accuracy", "recall", "precision"]
    labels = ["Water IoU", "Mean IoU", "OA", "Recall", "Precision"]
    paper_targets = [0.9580, 0.9719, 0.9937, 0.9742, 0.9829]

    x = np.arange(len(keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")

    bars1 = ax.bar(x - width, [paper_targets[i] for i in range(len(keys))],
                   width, label="Paper Target", color="#888888", alpha=0.7)
    bars2 = ax.bar(x, [teacher_metrics.get(k, 0) for k in keys],
                   width, label="Teacher (C-Band)", color="#4ecdc4", alpha=0.9)
    bars3 = ax.bar(x + width, [student_metrics.get(k, 0) for k in keys],
                   width, label="Student (S-Band KD)", color="#ff6b6b", alpha=0.9)

    ax.set_xlabel("Metric", color="lightgray")
    ax.set_ylabel("Score", color="lightgray")
    ax.set_title("Teacher vs Student Performance Comparison", color="white", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white")
    ax.tick_params(colors="lightgray")
    ax.set_ylim(0.8, 1.01)
    ax.legend(framealpha=0.3, labelcolor="white", facecolor="#1a1a2e")
    ax.grid(True, axis="y", alpha=0.2)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
        logger.info(f"Metrics bar plot saved: {output_path}")
    else:
        plt.show()
    plt.close(fig)


def _water_cmap():
    """Create a water segmentation colormap (non-water=black, water=blue)."""
    colors = [(0.1, 0.1, 0.1), (0.0, 0.4, 0.8)]  # black → blue
    return ListedColormap(colors)


def _make_error_map(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
) -> np.ndarray:
    """Create RGBA error map with TP/FP/FN/TN colors."""
    H, W = ground_truth.shape
    rgba = np.zeros((H, W, 4), dtype=np.float32)

    valid = ground_truth != 255
    water_gt = (ground_truth == 1) & valid
    water_pred = (prediction == 1) & valid

    # True Positive: both water
    tp_mask = water_gt & water_pred
    rgba[tp_mask] = WATER_COLORS["TP"]

    # False Positive: predicted water, ground truth non-water
    fp_mask = (~water_gt) & water_pred & valid
    rgba[fp_mask] = WATER_COLORS["FP"]

    # False Negative: missed water
    fn_mask = water_gt & (~water_pred) & valid
    rgba[fn_mask] = WATER_COLORS["FN"]

    return rgba
