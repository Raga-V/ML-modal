"""
Core Trainer Class — Shared Training Logic

Used by both teacher (train_teacher.py) and student (train_student.py).
Handles:
    - Epoch loop
    - Mixed precision (fp16)
    - Gradient accumulation (steps=4 from paper)
    - Metric tracking
    - Checkpoint management
    - TensorBoard logging
"""

import os
import time
import json
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable
from tqdm import tqdm

from evaluation.metrics import SegmentationMetrics, format_metrics_table
from training.callbacks import (
    ModelCheckpoint, CosineWarmupScheduler, EarlyStopping,
    TensorBoardLogger, GradientAccumulator
)

logger = logging.getLogger(__name__)


class Trainer:
    """
    Core trainer for SAR water segmentation models.

    Implements exact paper settings:
        - AdamW optimizer, LR=6e-5, weight decay=0.01
        - Gradient accumulation: 4 steps
        - Mixed precision: fp16
        - 50 epochs
        - Best model by Water IoU
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        config: dict,
        device: torch.device,
        checkpoint_dir: str,
        tensorboard_dir: str,
        loss_fn: Optional[Callable] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.loss_fn = loss_fn

        # ── Callbacks ──────────────────────────────────────────────────────
        training_cfg = config.get("training", {})
        self.epochs = training_cfg.get("epochs", 50)
        self.grad_accum_steps = training_cfg.get("gradient_accumulation_steps", 4)
        self.fp16 = training_cfg.get("fp16", True)
        self.log_interval = training_cfg.get("log_interval", 10)
        self.ignore_index = config.get("loss", {}).get("ignore_index", 255)

        # LR scheduler
        scheduler_cfg = config.get("scheduler", {})
        self.scheduler = CosineWarmupScheduler(
            optimizer=optimizer,
            warmup_epochs=scheduler_cfg.get("warmup_epochs", 2),
            total_epochs=self.epochs,
            min_lr=scheduler_cfg.get("min_lr", 1e-7),
        )

        # Mixed precision
        self.scaler = GradScaler(enabled=self.fp16)

        # Gradient accumulation
        self.grad_accumulator = GradientAccumulator(self.grad_accum_steps)

        # Checkpointing
        self.checkpoint_callback = ModelCheckpoint(
            checkpoint_dir=checkpoint_dir,
            metric_name=training_cfg.get("metric_for_best_model", "eval_water_iou"),
            greater_is_better=training_cfg.get("greater_is_better", True),
            save_total_limit=training_cfg.get("save_total_limit", 5),
            best_model_name=config.get("output", {}).get("best_model_name", "best_model.pth"),
        )

        # Early stopping
        self.early_stopping = EarlyStopping(patience=15)

        # TensorBoard
        self.tb_logger = TensorBoardLogger(tensorboard_dir)

        # Metrics
        self.train_metrics = SegmentationMetrics(ignore_index=self.ignore_index)
        self.val_metrics = SegmentationMetrics(ignore_index=self.ignore_index)

        # Training history
        self.history = {"train": [], "val": []}
        self.global_step = 0
        self.best_epoch = -1

        # Move model
        self.model = self.model.to(device)
        logger.info(f"Trainer initialized — device: {device}, epochs: {self.epochs}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        self.train_metrics.reset()

        epoch_losses = []
        step = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.epochs} [Train]",
            leave=False,
        )

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            # Forward pass with mixed precision
            with autocast(enabled=self.fp16, dtype=torch.float16):
                loss, logits = self._forward_step(pixel_values, labels)
                scaled_loss = loss / self.grad_accum_steps

            # Backward pass
            self.scaler.scale(scaled_loss).backward()

            # Optimizer step (after accumulation)
            if self.grad_accumulator.should_update():
                # Unscale gradients for clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            # Track metrics
            epoch_losses.append(loss.item())

            with torch.no_grad():
                import torch.nn.functional as F
                if logits.shape[-2:] != labels.shape[-2:]:
                    logits = F.interpolate(
                        logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
                    )
                preds = logits.argmax(dim=1)
                self.train_metrics.update(preds, labels)

            # Logging
            if step % self.log_interval == 0:
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                self.tb_logger.log_scalar("train/loss_step", loss.item(), self.global_step)

            step += 1

        # Epoch metrics
        train_m = self.train_metrics.compute()
        avg_loss = float(np.mean(epoch_losses))
        train_m["loss"] = avg_loss

        # Log to TensorBoard
        self.tb_logger.log_scalars("train_epoch", train_m, epoch)
        self.tb_logger.log_lr(self.optimizer, epoch)

        return train_m

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one validation epoch."""
        self.model.eval()
        self.val_metrics.reset()

        val_losses = []
        inference_times = []

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch}/{self.epochs} [Val]",
            leave=False,
        )

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            t0 = time.perf_counter()
            with autocast(enabled=self.fp16, dtype=torch.float16):
                loss, logits = self._forward_step(pixel_values, labels)
            inference_times.append(time.perf_counter() - t0)

            val_losses.append(loss.item())

            import torch.nn.functional as F
            if logits.shape[-2:] != labels.shape[-2:]:
                logits = F.interpolate(
                    logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
                )
            preds = logits.argmax(dim=1)
            self.val_metrics.update(preds, labels)

        # Compute metrics
        val_m = self.val_metrics.compute()
        val_m["loss"] = float(np.mean(val_losses))
        val_m["inference_time_per_patch"] = float(np.mean(inference_times))

        # Add eval_ prefix for checkpoint selection
        eval_metrics = {f"eval_{k}": v for k, v in val_m.items()}
        eval_metrics.update(val_m)

        # Log
        self.tb_logger.log_scalars("val_epoch", eval_metrics, epoch)

        return eval_metrics

    def _forward_step(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor,
    ):
        """Single forward step returning (loss, logits)."""
        if self.loss_fn is not None:
            return self.loss_fn(self.model, pixel_values, labels)

        # Default: use model's built-in loss if available, else criterion
        outputs = self.model(pixel_values=pixel_values, labels=labels)

        if hasattr(outputs, "loss") and outputs.loss is not None:
            loss = outputs.loss
            logits = outputs.logits
        else:
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            loss = self.criterion(logits, labels)

        return loss, logits

    def train(self) -> Dict[str, list]:
        """Full training loop."""
        logger.info(f"Starting training for {self.epochs} epochs")

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.val_epoch(epoch)

            # LR step
            self.scheduler.step()

            elapsed = time.time() - t0

            # Log epoch summary
            water_iou = val_metrics.get("water_iou", val_metrics.get("eval_water_iou", 0))
            oa = val_metrics.get("overall_accuracy", val_metrics.get("eval_overall_accuracy", 0))
            logger.info(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"val_water_iou={water_iou:.4f} | "
                f"val_OA={oa:.4f} | "
                f"lr={self.optimizer.param_groups[0]['lr']:.2e} | "
                f"time={elapsed:.1f}s"
            )

            # Checkpoint
            self.checkpoint_callback.step(
                model=self.model,
                epoch=epoch,
                metrics=val_metrics,
                optimizer_state=self.optimizer.state_dict(),
                scheduler_state=self.scheduler.state_dict(),
            )

            # History
            self.history["train"].append(train_metrics)
            self.history["val"].append(val_metrics)

            # Early stopping
            if self.early_stopping.step(val_metrics):
                logger.info(f"Early stopping at epoch {epoch}")
                break

            # Print formatted metrics every 5 epochs
            if epoch % 5 == 0:
                print(format_metrics_table(val_metrics, f"Validation — Epoch {epoch}"))

        # Save training history
        history_path = os.path.join(self.checkpoint_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2, default=str)

        self.tb_logger.close()

        logger.info(
            f"Training complete. "
            f"Best epoch: {self.checkpoint_callback.best_epoch} | "
            f"Best {self.checkpoint_callback.metric_name}: "
            f"{self.checkpoint_callback.best_metric:.4f}"
        )

        return self.history
