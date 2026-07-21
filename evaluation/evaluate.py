"""
Evaluation Script — Full Test Set Evaluation

Evaluates a trained model on the held-out test set and reports all metrics
from Table 2 of the reference paper:
    - Water IoU, Mean IoU, Overall Accuracy, Recall, Precision, Inference Time

Supports:
    - Teacher evaluation on C-Band test set
    - Student evaluation on S-Band test set
    - Single-pass and multi-pass (3×) inference comparison

Usage:
    # Evaluate teacher
    python evaluation/evaluate.py \\
        --model teacher \\
        --checkpoint weights/teacher/best_model.pth \\
        --config configs/teacher_cband.yaml

    # Evaluate student
    python evaluation/evaluate.py \\
        --model student \\
        --checkpoint weights/student/best_model.pth \\
        --config configs/student_sband.yaml \\
        --multi_pass 3
"""

import os
import sys
import json
import yaml
import time
import argparse
import logging
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.segformer_adapter import build_model, SARSegFormer
from datasets.sar_dataset import build_dataloader
from datasets.augmentation import get_val_transform
from evaluation.metrics import SegmentationMetrics, format_metrics_table

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def evaluate_model(
    model: SARSegFormer,
    test_loader,
    device: torch.device,
    ignore_index: int = 255,
    fp16: bool = True,
    multi_pass: int = 1,
) -> dict:
    """
    Evaluate model on test set.

    Multi-pass inference: averages logits from N forward passes with
    small random transformations (horizontal flip, 90° rotations).
    From paper Table 3: multi-pass provides marginal improvement.

    Args:
        model: Trained SARSegFormer
        test_loader: Test DataLoader
        device: Compute device
        ignore_index: Mask ignore value
        fp16: Use mixed precision
        multi_pass: Number of inference passes (1=single, 3=multi)

    Returns:
        Metrics dict matching paper Table 2
    """
    model.eval()
    metrics_calc = SegmentationMetrics(ignore_index=ignore_index)
    inference_times = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            t0 = time.perf_counter()

            if multi_pass == 1:
                # Single-pass inference (paper: sufficient, preferred)
                with torch.cuda.amp.autocast(enabled=fp16):
                    outputs = model(pixel_values=pixel_values)
                logits = outputs.logits

            else:
                # Multi-pass with TTA (Test-Time Augmentation)
                logits = _multi_pass_inference(model, pixel_values, multi_pass, fp16)

            inference_times.append(time.perf_counter() - t0)

            # Upsample to input resolution
            upsampled = F.interpolate(
                logits,
                size=pixel_values.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            preds = upsampled.argmax(dim=1)
            metrics_calc.update(preds, labels)

    metrics = metrics_calc.compute()
    n = len(test_loader.dataset)
    avg_time = np.mean(inference_times) / test_loader.batch_size
    metrics["avg_inference_time_per_patch_s"] = float(avg_time)
    metrics["num_test_samples"] = n
    metrics["multi_pass"] = multi_pass

    return metrics


def _multi_pass_inference(
    model,
    pixel_values: torch.Tensor,
    n_passes: int,
    fp16: bool,
) -> torch.Tensor:
    """
    Multi-pass inference with TTA.

    Passes:
        1. Original
        2. Horizontal flip → predict → unflip
        3. 90° rotation → predict → un-rotate

    Averages softmax logits across passes for final prediction.
    """
    passes = []

    with torch.cuda.amp.autocast(enabled=fp16):
        # Pass 1: original
        out = model(pixel_values=pixel_values)
        logits = out.logits
        passes.append(F.softmax(logits, dim=1))

        if n_passes >= 2:
            # Pass 2: horizontal flip
            flipped = torch.flip(pixel_values, dims=[3])
            out_f = model(pixel_values=flipped)
            logits_f = torch.flip(out_f.logits, dims=[3])
            passes.append(F.softmax(logits_f, dim=1))

        if n_passes >= 3:
            # Pass 3: 90° rotation
            rotated = torch.rot90(pixel_values, k=1, dims=[2, 3])
            out_r = model(pixel_values=rotated)
            logits_r = torch.rot90(out_r.logits, k=-1, dims=[2, 3])
            passes.append(F.softmax(logits_r, dim=1))

    # Average and return as raw logits (no need to re-softmax for argmax)
    return torch.stack(passes, dim=0).mean(dim=0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained SAR water segmentation model")
    parser.add_argument("--model", type=str, required=True, choices=["teacher", "student"],
                        help="Model type to evaluate")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--multi_pass", type=int, default=1, choices=[1, 2, 3],
                        help="Number of inference passes (1=single, 3=multi-TTA)")
    parser.add_argument("--output_dir", type=str, default=None, help="Save results JSON here")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Build model ────────────────────────────────────────────────────────
    model_cfg = config["model"]
    model = build_model(
        variant=model_cfg.get("variant", "b0"),
        num_labels=model_cfg.get("num_labels", 2),
        in_channels=model_cfg.get("input_channels", 2),
        local_weights=args.checkpoint,
    ).to(device)

    logger.info(f"Model loaded from: {args.checkpoint}")
    logger.info(f"Parameters: {model.num_parameters / 1e6:.2f}M")

    # ── Test data ──────────────────────────────────────────────────────────
    data_cfg = config["data"]
    splits_dir = data_cfg.get("splits_dir", "data/splits")
    split_key = "cband" if args.model == "teacher" else "sband"

    manifest_path = os.path.join(data_cfg["processed_dir"], "patch_manifest.json")

    test_loader = build_dataloader(
        manifest_path=manifest_path,
        split_file=os.path.join(splits_dir, f"{split_key}_test.txt"),
        transform=get_val_transform(),
        batch_size=config["training"]["eval_batch_size"],
        num_workers=data_cfg.get("num_workers", 8),
        shuffle=False,
        drop_last=False,
        patch_size=data_cfg.get("patch_size", 1024),
        ignore_index=config["loss"].get("ignore_index", 255),
    )

    logger.info(f"Test samples: {len(test_loader.dataset)}")

    # ── Evaluate ───────────────────────────────────────────────────────────
    logger.info(f"Evaluating with {args.multi_pass}-pass inference...")
    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        ignore_index=config["loss"].get("ignore_index", 255),
        fp16=config["training"].get("fp16", True),
        multi_pass=args.multi_pass,
    )

    # ── Report ─────────────────────────────────────────────────────────────
    print(format_metrics_table(metrics, f"{args.model.upper()} Test Results ({args.multi_pass}-pass)"))

    # Compare to paper targets
    paper_targets = {
        "teacher": {
            "water_iou": 0.9580,
            "mean_iou": 0.9719,
            "overall_accuracy": 0.9937,
            "recall": 0.9742,
            "precision": 0.9829,
        }
    }

    if args.model in paper_targets:
        print("\n  📊 Comparison to Paper (Table 2 — SegFormer-B0):")
        for k, target in paper_targets[args.model].items():
            achieved = metrics.get(k, 0)
            status = "✅" if achieved >= target - 0.005 else "⚠️"
            print(f"  {status} {k:<30} achieved={achieved:.4f}  target≥{target:.4f}")

    # Save results
    output_dir = args.output_dir or config.get("output", {}).get("results_dir", "results")
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(
        output_dir,
        f"{args.model}_eval_{args.multi_pass}pass_results.json"
    )
    with open(results_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Results saved: {results_path}")


if __name__ == "__main__":
    main()
