"""
Student Fine-Tuning via Full Knowledge Distillation — NISAR S-Band

Fine-tunes SegFormer-B0 student on NISAR S-Band data using:
    - Soft-label KD (KL-divergence, T=4.0)
    - Feature alignment (all 4 encoder stages)
    - Attention transfer
    - Task loss (CE on hard labels)

Teacher: frozen C-Band model (weights/teacher/best_model.pth)
Student: SegFormer-B0 initialized from same pretrained checkpoint

Total loss:
    L = α*L_task + β*L_soft_KD + γ*(L_feature + λ_att*L_attention)
    α=0.4, β=0.3, γ=0.3, λ_att=0.1

Usage:
    python training/train_student.py --config configs/student_sband.yaml
    python training/train_student.py --config configs/student_sband.yaml --debug
"""

import os
import sys
import yaml
import argparse
import logging
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.distillation_model import DistillationModel
from models.losses import SegmentationCELoss
from datasets.sar_dataset import build_dataloader
from datasets.augmentation import get_train_transform, get_val_transform
from evaluation.metrics import SegmentationMetrics, format_metrics_table
from training.callbacks import (
    ModelCheckpoint, CosineWarmupScheduler, EarlyStopping,
    TensorBoardLogger, GradientAccumulator
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/train_student.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def build_optimizer_kd(
    distillation_model: DistillationModel,
    config: dict,
) -> torch.optim.Optimizer:
    """
    Build AdamW optimizer for student + feature adapters only.
    Teacher parameters are excluded (frozen).
    """
    opt_cfg = config.get("optimizer", {})

    params_to_optimize = distillation_model.parameters_to_optimize()

    # Separate decay / no-decay
    decay_params = []
    no_decay_params = []

    for param in params_to_optimize:
        if param.ndim <= 1:  # bias, LayerNorm weights
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": opt_cfg.get("weight_decay", 0.01)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=opt_cfg.get("lr", 1e-5),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
        eps=opt_cfg.get("eps", 1e-8),
    )

    trainable = sum(p.numel() for p in params_to_optimize if p.requires_grad)
    logger.info(f"Trainable parameters: {trainable / 1e6:.2f}M (student + adapters)")
    return optimizer


def train_epoch_kd(
    model: DistillationModel,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    grad_accumulator: GradientAccumulator,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    fp16: bool = True,
    log_interval: int = 10,
    tb_logger: TensorBoardLogger = None,
    global_step: int = 0,
    ignore_index: int = 255,
) -> tuple:
    """One KD training epoch."""
    model.train()
    model.teacher.eval()  # Always keep teacher in eval mode

    metrics_calc = SegmentationMetrics(ignore_index=ignore_index)
    loss_accum = {"total": [], "task": [], "kd_soft": [], "feat": [], "att": []}

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [KD Train]", leave=False)

    for step, batch in enumerate(pbar):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with autocast(enabled=fp16, dtype=torch.float16):
            results = model(pixel_values=pixel_values, labels=labels, training=True)
            loss_dict = results["loss_dict"]
            total_loss = loss_dict["total"] / grad_accumulator.accumulation_steps

        scaler.scale(total_loss).backward()

        if grad_accumulator.should_update():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters_to_optimize(), max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        # Track losses
        for k in loss_accum:
            if k in loss_dict:
                loss_accum[k].append(loss_dict[k].item())

        # Track metrics
        with torch.no_grad():
            student_logits = results["student_logits"]
            if student_logits.shape[-2:] != labels.shape[-2:]:
                student_logits = F.interpolate(
                    student_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
                )
            preds = student_logits.argmax(dim=1)
            metrics_calc.update(preds, labels)

        if step % log_interval == 0:
            pbar.set_postfix({
                "L": f"{loss_dict['total'].item():.4f}",
                "task": f"{loss_dict['task'].item():.4f}",
                "kd": f"{loss_dict['kd_soft'].item():.4f}",
            })
            if tb_logger:
                for k, v in loss_dict.items():
                    tb_logger.log_scalar(f"kd_train/{k}_step", v.item(), global_step)

    train_metrics = metrics_calc.compute()
    for k, v in loss_accum.items():
        if v:
            train_metrics[f"loss_{k}"] = float(np.mean(v))

    return train_metrics, global_step


@torch.no_grad()
def val_epoch_kd(
    model: DistillationModel,
    loader,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    fp16: bool = True,
    ignore_index: int = 255,
) -> dict:
    """One KD validation epoch."""
    model.eval()
    metrics_calc = SegmentationMetrics(ignore_index=ignore_index)
    val_losses = []
    inference_times = []

    ce_criterion = SegmentationCELoss(ignore_index=ignore_index)

    for batch in tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [KD Val]", leave=False):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        t0 = time.perf_counter()
        with autocast(enabled=fp16, dtype=torch.float16):
            results = model(pixel_values=pixel_values, labels=labels, training=True)
        inference_times.append(time.perf_counter() - t0)

        val_losses.append(results["loss_dict"]["total"].item())

        student_logits = results["student_logits"]
        if student_logits.shape[-2:] != labels.shape[-2:]:
            student_logits = F.interpolate(
                student_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
            )
        preds = student_logits.argmax(dim=1)
        metrics_calc.update(preds, labels)

    val_m = metrics_calc.compute()
    val_m["loss"] = float(np.mean(val_losses))
    val_m["inference_time_per_patch"] = float(np.mean(inference_times))

    return {f"eval_{k}": v for k, v in val_m.items()}


def main():
    parser = argparse.ArgumentParser(description="Student KD fine-tuning on NISAR S-Band")
    parser.add_argument("--config", type=str, default="configs/student_sband.yaml")
    parser.add_argument("--teacher_checkpoint", type=str, default=None)
    parser.add_argument("--student_checkpoint", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.teacher_checkpoint:
        config["teacher"]["checkpoint"] = args.teacher_checkpoint
    if args.debug:
        config["training"]["epochs"] = 2
        config["data"]["num_workers"] = 1
        config["training"]["batch_size_per_gpu"] = 2

    set_seed(config["training"].get("seed", 42))
    os.makedirs("logs", exist_ok=True)
    os.makedirs(config["output"]["checkpoint_dir"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Build Distillation Model ───────────────────────────────────────────
    loss_cfg = config.get("loss", {})
    kd_cfg = config.get("distillation", {})

    distil_model = DistillationModel(
        teacher_variant=config["teacher"].get("variant", "b0"),
        student_variant=config["model"].get("variant", "b0"),
        teacher_checkpoint=config["teacher"]["checkpoint"],
        student_checkpoint=args.student_checkpoint,
        num_labels=config["model"].get("num_labels", 2),
        in_channels=config["model"].get("input_channels", 2),
        alpha=loss_cfg.get("alpha", 0.4),
        beta=loss_cfg.get("beta", 0.3),
        gamma=loss_cfg.get("gamma", 0.3),
        lambda_att=kd_cfg.get("attention_loss_weight", 0.1),
        temperature=loss_cfg.get("kd_temperature", 4.0),
        ignore_index=loss_cfg.get("ignore_index", 255),
        feature_stages=kd_cfg.get("feature_stages", [0, 1, 2, 3]),
        use_attention_transfer=kd_cfg.get("attention_transfer", True),
    ).to(device)

    # ── Data ──────────────────────────────────────────────────────────────
    data_cfg = config["data"]
    aug_cfg = config.get("augmentation", {})

    train_transform = get_train_transform(
        patch_size=data_cfg.get("patch_size", 1024),
        **{k: aug_cfg.get(k, v) for k, v in [
            ("random_flip_h", 0.5), ("random_flip_v", 0.25),
            ("random_rotate_90", 0.5), ("brightness", 0.15),
            ("speckle_noise", 0.1),
        ]},
    )

    manifest_path = os.path.join(data_cfg["processed_dir"], "patch_manifest.json")
    splits_dir = data_cfg.get("splits_dir", "data/splits")

    train_loader = build_dataloader(
        manifest_path=manifest_path,
        split_file=os.path.join(splits_dir, "sband_train.txt"),
        transform=train_transform,
        batch_size=config["training"]["batch_size_per_gpu"],
        num_workers=data_cfg.get("num_workers", 8),
        shuffle=True,
        pin_memory=data_cfg.get("pin_memory", True),
        patch_size=data_cfg.get("patch_size", 1024),
        ignore_index=loss_cfg.get("ignore_index", 255),
        drop_last=True,
    )

    val_loader = build_dataloader(
        manifest_path=manifest_path,
        split_file=os.path.join(splits_dir, "sband_val.txt"),
        transform=get_val_transform(),
        batch_size=config["training"]["eval_batch_size"],
        num_workers=data_cfg.get("num_workers", 8),
        shuffle=False,
        pin_memory=True,
        patch_size=data_cfg.get("patch_size", 1024),
        ignore_index=loss_cfg.get("ignore_index", 255),
        drop_last=False,
    )

    # ── Optimizer + Scheduler ─────────────────────────────────────────────
    optimizer = build_optimizer_kd(distil_model, config)
    epochs = config["training"]["epochs"]
    scheduler_cfg = config.get("scheduler", {})
    scheduler = CosineWarmupScheduler(
        optimizer=optimizer,
        warmup_epochs=scheduler_cfg.get("warmup_epochs", 2),
        total_epochs=epochs,
        min_lr=scheduler_cfg.get("min_lr", 1e-8),
    )
    scaler = GradScaler(enabled=config["training"].get("fp16", True))
    grad_accumulator = GradientAccumulator(config["training"].get("gradient_accumulation_steps", 4))

    # ── Callbacks ─────────────────────────────────────────────────────────
    log_cfg = config.get("logging", {})
    checkpoint_cb = ModelCheckpoint(
        checkpoint_dir=config["output"]["checkpoint_dir"],
        metric_name="eval_water_iou",
        best_model_name=config["output"].get("best_model_name", "best_model.pth"),
        save_total_limit=config["training"].get("save_total_limit", 5),
    )
    early_stopping = EarlyStopping(patience=10, metric_name="eval_water_iou")
    tb_logger = TensorBoardLogger(log_cfg.get("tensorboard_dir", "runs/student"))

    global_step = 0

    # ── Training Loop ─────────────────────────────────────────────────────
    logger.info(f"Starting Full KD distillation for {epochs} epochs")
    logger.info(f"Loss weights: α={loss_cfg.get('alpha',0.4)}, β={loss_cfg.get('beta',0.3)}, γ={loss_cfg.get('gamma',0.3)}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # Train
        train_metrics, global_step = train_epoch_kd(
            distil_model, train_loader, optimizer, scaler, grad_accumulator,
            device, epoch, epochs,
            fp16=config["training"].get("fp16", True),
            log_interval=config["training"].get("log_interval", 10),
            tb_logger=tb_logger,
            global_step=global_step,
            ignore_index=loss_cfg.get("ignore_index", 255),
        )

        # Validate
        val_metrics = val_epoch_kd(
            distil_model, val_loader, device, epoch, epochs,
            fp16=config["training"].get("fp16", True),
            ignore_index=loss_cfg.get("ignore_index", 255),
        )

        scheduler.step()
        elapsed = time.time() - t0

        water_iou = val_metrics.get("eval_water_iou", 0)
        logger.info(
            f"Epoch {epoch:3d}/{epochs} | "
            f"loss={train_metrics.get('loss_total', 0):.4f} | "
            f"val_water_iou={water_iou:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e} | "
            f"time={elapsed:.1f}s"
        )

        # Log to TensorBoard
        tb_logger.log_scalars("kd_train_epoch", train_metrics, epoch)
        tb_logger.log_scalars("kd_val_epoch", val_metrics, epoch)
        tb_logger.log_lr(optimizer, epoch)

        # Checkpoint — save student model only
        checkpoint_cb.step(
            model=distil_model.student,
            epoch=epoch,
            metrics=val_metrics,
            optimizer_state=optimizer.state_dict(),
            scheduler_state=scheduler.state_dict(),
        )

        # Early stopping
        if early_stopping.step(val_metrics):
            logger.info(f"Early stopping at epoch {epoch}")
            break

        if epoch % 5 == 0:
            print(format_metrics_table(val_metrics, f"Student KD Validation — Epoch {epoch}"))

    tb_logger.close()
    logger.info(
        f"KD Training complete! "
        f"Best epoch: {checkpoint_cb.best_epoch} | "
        f"Best Water IoU: {checkpoint_cb.best_metric:.4f}"
    )

    # Save student checkpoint config
    import json
    with open(os.path.join(config["output"]["checkpoint_dir"], "config.yaml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)


if __name__ == "__main__":
    main()
