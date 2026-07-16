"""
Training Callbacks — Checkpoint, LR Scheduler, EarlyStopping, TensorBoard

Provides:
    - ModelCheckpoint: saves best/latest checkpoints based on Water IoU
    - CosineWarmupScheduler: LR schedule from paper (cosine with warmup)
    - EarlyStopping: optional early stopping
    - TensorBoardLogger: training metric logging
"""

import os
import math
import json
import shutil
import logging
from typing import Dict, Optional, List
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Model Checkpoint
# ──────────────────────────────────────────────────────────────────────────────

class ModelCheckpoint:
    """
    Save checkpoints during training.

    - Saves best model based on primary metric (Water IoU)
    - Saves latest model every epoch
    - Keeps last N checkpoints to manage disk space
    """

    def __init__(
        self,
        checkpoint_dir: str,
        metric_name: str = "eval_water_iou",
        greater_is_better: bool = True,
        save_total_limit: int = 5,
        best_model_name: str = "best_model.pth",
        verbose: bool = True,
    ):
        self.checkpoint_dir = checkpoint_dir
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.save_total_limit = save_total_limit
        self.best_model_name = best_model_name
        self.verbose = verbose

        os.makedirs(checkpoint_dir, exist_ok=True)

        self.best_metric = float("-inf") if greater_is_better else float("inf")
        self.best_epoch = -1
        self.saved_checkpoints: List[str] = []

    def is_best(self, metric_value: float) -> bool:
        """Check if this metric value is the best so far."""
        if self.greater_is_better:
            return metric_value > self.best_metric
        return metric_value < self.best_metric

    def step(
        self,
        model: nn.Module,
        epoch: int,
        metrics: Dict[str, float],
        optimizer_state: Optional[dict] = None,
        scheduler_state: Optional[dict] = None,
        extra: Optional[dict] = None,
    ) -> bool:
        """
        Save checkpoint if metrics improved.

        Returns:
            True if this was the best model
        """
        metric_value = metrics.get(self.metric_name, 0.0)

        # Always save latest
        latest_path = os.path.join(self.checkpoint_dir, "latest.pth")
        self._save(model, latest_path, epoch, metrics, optimizer_state, scheduler_state, extra)

        # Save epoch checkpoint
        epoch_path = os.path.join(self.checkpoint_dir, f"epoch_{epoch:03d}.pth")
        self._save(model, epoch_path, epoch, metrics, optimizer_state, scheduler_state, extra)
        self.saved_checkpoints.append(epoch_path)

        # Clean old checkpoints (keep last N)
        self._cleanup()

        # Check if best
        if self.is_best(metric_value):
            self.best_metric = metric_value
            self.best_epoch = epoch
            best_path = os.path.join(self.checkpoint_dir, self.best_model_name)
            shutil.copy2(epoch_path, best_path)

            if self.verbose:
                logger.info(
                    f"[Checkpoint] New best at epoch {epoch}: "
                    f"{self.metric_name}={metric_value:.4f} → {best_path}"
                )
            return True

        return False

    def _save(
        self,
        model: nn.Module,
        path: str,
        epoch: int,
        metrics: dict,
        optimizer_state: Optional[dict],
        scheduler_state: Optional[dict],
        extra: Optional[dict],
    ) -> None:
        checkpoint = {
            "epoch": epoch,
            "metrics": metrics,
            "model_state_dict": model.state_dict(),
        }
        if optimizer_state:
            checkpoint["optimizer_state_dict"] = optimizer_state
        if scheduler_state:
            checkpoint["scheduler_state_dict"] = scheduler_state
        if extra:
            checkpoint.update(extra)

        torch.save(checkpoint, path)

    def _cleanup(self) -> None:
        """Remove old checkpoints beyond save_total_limit."""
        while len(self.saved_checkpoints) > self.save_total_limit:
            old_path = self.saved_checkpoints.pop(0)
            if os.path.exists(old_path):
                os.remove(old_path)
                logger.debug(f"Removed old checkpoint: {old_path}")


# ──────────────────────────────────────────────────────────────────────────────
# LR Scheduler — Cosine with Warmup
# ──────────────────────────────────────────────────────────────────────────────

class CosineWarmupScheduler(_LRScheduler):
    """
    Cosine annealing with linear warmup.

    Warmup: linear ramp from 0 → base_lr over warmup_epochs
    Annealing: cosine decay from base_lr → min_lr over remaining epochs
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-7,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> List[float]:
        epoch = self.last_epoch

        if epoch < self.warmup_epochs:
            # Linear warmup
            alpha = epoch / max(self.warmup_epochs, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]

        # Cosine annealing
        progress = (epoch - self.warmup_epochs) / max(
            self.total_epochs - self.warmup_epochs, 1
        )
        cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))

        return [
            self.min_lr + (base_lr - self.min_lr) * cosine_factor
            for base_lr in self.base_lrs
        ]


# ──────────────────────────────────────────────────────────────────────────────
# Early Stopping
# ──────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Early stopping based on validation metric.

    Stops training if metric doesn't improve for `patience` epochs.
    """

    def __init__(
        self,
        patience: int = 10,
        metric_name: str = "eval_water_iou",
        greater_is_better: bool = True,
        min_delta: float = 1e-4,
    ):
        self.patience = patience
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.min_delta = min_delta
        self.counter = 0
        self.best_metric = float("-inf") if greater_is_better else float("inf")

    def step(self, metrics: Dict[str, float]) -> bool:
        """
        Update state.

        Returns:
            True if training should stop
        """
        value = metrics.get(self.metric_name, 0.0)

        if self.greater_is_better:
            improved = value > self.best_metric + self.min_delta
        else:
            improved = value < self.best_metric - self.min_delta

        if improved:
            self.best_metric = value
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            logger.info(
                f"[EarlyStopping] No improvement for {self.patience} epochs. "
                f"Best {self.metric_name}: {self.best_metric:.4f}"
            )
            return True

        return False


# ──────────────────────────────────────────────────────────────────────────────
# TensorBoard Logger
# ──────────────────────────────────────────────────────────────────────────────

class TensorBoardLogger:
    """TensorBoard logging wrapper."""

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.log_dir = log_dir
        logger.info(f"TensorBoard logs: {log_dir}")

    def log_scalars(self, tag: str, scalar_dict: Dict[str, float], step: int) -> None:
        """Log multiple scalars under a common tag."""
        for name, value in scalar_dict.items():
            self.writer.add_scalar(f"{tag}/{name}", value, global_step=step)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, value, global_step=step)

    def log_image(self, tag: str, image_tensor: torch.Tensor, step: int) -> None:
        """Log image tensor (C, H, W) to TensorBoard."""
        self.writer.add_image(tag, image_tensor, global_step=step)

    def log_lr(self, optimizer: torch.optim.Optimizer, step: int) -> None:
        for i, pg in enumerate(optimizer.param_groups):
            self.writer.add_scalar(f"lr/group_{i}", pg["lr"], global_step=step)

    def close(self) -> None:
        self.writer.close()


# ──────────────────────────────────────────────────────────────────────────────
# Gradient Accumulation Helper
# ──────────────────────────────────────────────────────────────────────────────

class GradientAccumulator:
    """
    Manages gradient accumulation for effective larger batch sizes.

    From paper: gradient_accumulation_steps = 4
    Effective batch = 4 (per GPU) × 4 (accumulation) = 16 per GPU
    """

    def __init__(self, accumulation_steps: int = 4):
        self.accumulation_steps = accumulation_steps
        self.current_step = 0

    def should_update(self) -> bool:
        """Return True when optimizer should step."""
        self.current_step += 1
        if self.current_step >= self.accumulation_steps:
            self.current_step = 0
            return True
        return False

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Scale loss by accumulation steps for correct gradient magnitude."""
        return loss / self.accumulation_steps

    def reset(self) -> None:
        self.current_step = 0
