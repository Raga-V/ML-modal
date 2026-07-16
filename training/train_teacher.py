"""
Teacher Training Script — C-Band SAR Water Segmentation

Trains SegFormer-B0/B1 on C-Band SAR data to replicate reference paper accuracy:
    - Water IoU: ≥ 0.9580 (paper: 0.9580)
    - Overall Accuracy: ≥ 0.9937 (paper: 0.9937)

Exact hyperparameters from paper:
    - AdamW, LR=6e-5, weight_decay=0.01
    - Batch size: 4 per GPU, gradient accumulation: 4
    - 50 epochs, mixed precision fp16
    - Cosine LR with warmup
    - Best model by Water IoU

Usage:
    python training/train_teacher.py --config configs/teacher_cband.yaml
    python training/train_teacher.py --config configs/teacher_cband.yaml --variant b1
    python training/train_teacher.py --config configs/teacher_cband.yaml --debug --epochs 2
"""

import os
import sys
import yaml
import argparse
import logging
import random
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.segformer_adapter import build_model, SARSegFormer
from models.losses import SegmentationCELoss
from datasets.sar_dataset import build_dataloader
from datasets.augmentation import get_train_transform, get_val_transform
from training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/train_teacher.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """
    Build AdamW optimizer with paper hyperparameters.

    Paper:
        - Optimizer: AdamW
        - LR: 6×10⁻⁵
        - Weight decay: 0.01
        - β₁=0.9, β₂=0.999, ε=1×10⁻⁸
    """
    opt_cfg = config.get("optimizer", {})

    # Separate weight decay groups: no decay for LayerNorm, biases
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ["bias", "LayerNorm", "layer_norm", "norm"]):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": opt_cfg.get("weight_decay", 0.01)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=opt_cfg.get("lr", 6e-5),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
        eps=opt_cfg.get("eps", 1e-8),
    )

    return optimizer


def main():
    parser = argparse.ArgumentParser(description="Train SegFormer teacher on C-Band SAR")
    parser.add_argument("--config", type=str, default="configs/teacher_cband.yaml")
    parser.add_argument("--variant", type=str, default=None, help="Override model variant (b0/b1)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--debug", action="store_true", help="Debug mode (2 epochs, 1 worker)")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    if args.variant:
        config["model"]["variant"] = args.variant
        config["model"]["checkpoint"] = f"nvidia/segformer-{args.variant}-finetuned-ade-512-512"

    if args.epochs:
        config["training"]["epochs"] = args.epochs

    if args.debug:
        config["training"]["epochs"] = 2
        config["data"]["num_workers"] = 1
        config["training"]["batch_size_per_gpu"] = 2
        logger.info("DEBUG MODE: 2 epochs, reduced batch size")

    # Setup
    seed = config["training"].get("seed", 42)
    set_seed(seed)

    os.makedirs("logs", exist_ok=True)
    os.makedirs(config["output"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["output"].get("results_dir", "results/teacher"), exist_ok=True)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Build Model ────────────────────────────────────────────────────────
    model_cfg = config["model"]
    model = build_model(
        variant=model_cfg.get("variant", "b0"),
        num_labels=model_cfg.get("num_labels", 2),
        in_channels=model_cfg.get("input_channels", 2),
        checkpoint=model_cfg.get("checkpoint"),
    )

    # Resume from checkpoint
    if args.resume and os.path.exists(args.resume):
        logger.info(f"Resuming from: {args.resume}")
        model.load_checkpoint(args.resume)

    # Multi-GPU
    if torch.cuda.device_count() > 1:
        logger.info(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # ── Data ──────────────────────────────────────────────────────────────
    data_cfg = config["data"]
    aug_cfg = config.get("augmentation", {})

    train_transform = get_train_transform(
        patch_size=data_cfg.get("patch_size", 1024),
        random_flip_h=aug_cfg.get("random_flip_h", 0.5),
        random_flip_v=aug_cfg.get("random_flip_v", 0.25),
        random_rotate_90=aug_cfg.get("random_rotate_90", 0.5),
        brightness=aug_cfg.get("random_brightness", 0.2),
        speckle_noise=aug_cfg.get("speckle_noise", 0.1),
        cutout_prob=aug_cfg.get("cutout_prob", 0.1),
    )
    val_transform = get_val_transform()

    manifest_path = os.path.join(data_cfg["processed_dir"], "patch_manifest.json")
    splits_dir = data_cfg.get("splits_dir", "data/splits")

    train_loader = build_dataloader(
        manifest_path=manifest_path,
        split_file=os.path.join(splits_dir, "cband_train.txt"),
        transform=train_transform,
        batch_size=config["training"]["batch_size_per_gpu"],
        num_workers=data_cfg.get("num_workers", 8),
        shuffle=True,
        pin_memory=data_cfg.get("pin_memory", True),
        patch_size=data_cfg.get("patch_size", 1024),
        ignore_index=config["loss"].get("ignore_index", 255),
        drop_last=config["training"].get("dataloader_drop_last", True),
    )

    val_loader = build_dataloader(
        manifest_path=manifest_path,
        split_file=os.path.join(splits_dir, "cband_val.txt"),
        transform=val_transform,
        batch_size=config["training"]["eval_batch_size"],
        num_workers=data_cfg.get("num_workers", 8),
        shuffle=False,
        pin_memory=data_cfg.get("pin_memory", True),
        patch_size=data_cfg.get("patch_size", 1024),
        ignore_index=config["loss"].get("ignore_index", 255),
        drop_last=False,
        # Stratified sampling for validation (paper: 100 samples)
        stratified=False,  # Set True to replicate stratified val sampling
    )

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # ── Loss ──────────────────────────────────────────────────────────────
    criterion = SegmentationCELoss(
        ignore_index=config["loss"].get("ignore_index", 255),
        reduction=config["loss"].get("reduction", "mean"),
    )

    # ── Optimizer ─────────────────────────────────────────────────────────
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    optimizer = build_optimizer(base_model, config)

    logger.info(
        f"Training: SegFormer-{model_cfg.get('variant', 'b0').upper()} | "
        f"LR={config['optimizer']['lr']} | "
        f"Epochs={config['training']['epochs']} | "
        f"BS={config['training']['batch_size_per_gpu']} × "
        f"Accum={config['training']['gradient_accumulation_steps']}"
    )

    # ── Trainer ───────────────────────────────────────────────────────────
    log_cfg = config.get("logging", {})
    trainer = Trainer(
        model=base_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        config=config,
        device=device,
        checkpoint_dir=config["output"]["checkpoint_dir"],
        tensorboard_dir=log_cfg.get("tensorboard_dir", "runs/teacher"),
    )

    # ── Train ─────────────────────────────────────────────────────────────
    logger.info("Starting teacher training...")
    history = trainer.train()

    logger.info(
        f"Training complete! "
        f"Best epoch: {trainer.checkpoint_callback.best_epoch} | "
        f"Best Water IoU: {trainer.checkpoint_callback.best_metric:.4f}"
    )

    # Save final config
    import json
    with open(os.path.join(config["output"]["checkpoint_dir"], "config.yaml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)


if __name__ == "__main__":
    main()
