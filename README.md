# NISAR S-Band Water Body Segmentation
## Teacher-Student Knowledge Distillation from C-Band SAR

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This project trains a **SegFormer-based teacher model** on C-Band SAR data (Sentinel-1 + EOS-04) to achieve state-of-the-art water body segmentation (Water IoU ≥ 0.95), then **fine-tunes a student model** on NISAR S-Band data using **Full Knowledge Distillation** — including soft-label KD, feature-level alignment, and attention transfer across all SegFormer encoder stages.

### Key Results (Reference Paper — C-Band Teacher)(base) [nrsc@localhost ML-modal]$ python preprocessing/dataset_builder.py --sensor cband --input data/raw/cband --output data/processed/cband
Traceback (most recent call last):
  File "/home/nrsc/Water-Segmentation-Model/ML-modal/preprocessing/dataset_builder.py", line 30, in <module>
    from preprocessing.noise_filter import noise_filter_raw
ModuleNotFoundError: No module named 'preprocessing'
(base) [nrsc@localhost ML-modal]$ 
| Metric | SegFormer-B0 | SegFormer-B1 |
|---|---|---|
| Water IoU | **0.9580** | 0.9521 |
| Mean IoU | 0.9719 | 0.9753 |
| Overall Accuracy | **0.9937** | 0.9928 |
| Avg. Inference Time | 0.0237 s/patch | 0.0350 s/patch |

---

## Architecture

```
C-Band SAR Data (Sentinel-1 / EOS-04)
        │
        ▼
┌─────────────────────────────────────────────┐
│            PREPROCESSING PIPELINE           │
│  Median Filter → Backscatter Conversion     │
│  (Sigma/Beta/Gamma Naught) → 1%-99% Norm   │
│  → 1024×1024 Patch Extraction               │
└─────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│         TEACHER MODEL (C-Band)              │
│  SegFormer-B0 / B1 (ADE20K pretrained)      │
│  2-channel input (HH, HV)                   │
│  Cross-Entropy Loss, ignore_index=255        │
│  AdamW LR=6e-5, 50 epochs, fp16             │
└─────────────────────────────────────────────┘
        │
        ▼ (Frozen Teacher)
┌─────────────────────────────────────────────┐
│      KNOWLEDGE DISTILLATION → S-Band        │
│  Soft Label KD (KL-Divergence, T=4)         │
│  Feature Alignment (All 4 encoder stages)   │
│  Attention Transfer                          │
│  NISAR S-Band fine-tuning                   │
└─────────────────────────────────────────────┘
```

---

## Project Structure

```
ML Model/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── teacher_cband.yaml      # Exact hyperparams from paper
│   ├── student_sband.yaml      # S-Band fine-tuning config
│   └── distillation.yaml       # Full KD config
├── data/
│   ├── raw/cband/              # Sentinel-1 / EOS-04 raw scenes
│   ├── raw/sband/              # NISAR S-Band scenes
│   ├── processed/              # Preprocessed TIFs
│   ├── masks/                  # Water reference masks
│   └── splits/                 # train/val/test split files
├── preprocessing/
│   ├── noise_filter.py         # Median filter (GDAL)
│   ├── backscatter.py          # Sigma/Beta/Gamma Naught
│   ├── patch_extractor.py      # 1024×1024 patches
│   ├── normalize.py            # 1%-99% percentile norm
│   └── dataset_builder.py      # Full pipeline orchestrator
├── models/
│   ├── segformer_adapter.py    # 2-channel SAR SegFormer
│   ├── distillation_model.py   # Teacher-Student wrapper
│   └── losses.py               # CE, Dice, KD, Feature losses
├── datasets/
│   ├── sar_dataset.py          # PyTorch Dataset
│   └── augmentation.py         # SAR augmentations
├── training/
│   ├── train_teacher.py        # Teacher training
│   ├── train_student.py        # Student KD fine-tuning
│   ├── trainer.py              # Core trainer
│   └── callbacks.py            # Checkpoint, LR, EarlyStopping
├── evaluation/
│   ├── metrics.py              # IoU, OA, Recall, Precision
│   ├── evaluate.py             # Full evaluation script
│   └── visualize.py            # Segmentation visualizations
├── inference/
│   ├── infer_scene.py          # Full-scene inference
│   └── stitch_patches.py       # Patch stitching
├── weights/
│   ├── pretrained/             # HuggingFace cached weights
│   ├── teacher/                # Best teacher checkpoints
│   └── student/                # Best student checkpoints
├── scripts/
│   ├── download_sentinel1.py   # Copernicus API downloader
│   ├── download_nisar_proxy.py # NISAR data helper
│   ├── generate_splits.py      # Create train/val/test splits
│   └── run_full_pipeline.bat   # End-to-end pipeline
└── notebooks/
    ├── 01_data_exploration.ipynb
    ├── 02_teacher_training.ipynb
    ├── 03_distillation.ipynb
    └── 04_evaluation_viz.ipynb
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
Place your C-Band SAR scenes in `data/raw/cband/` and water masks in `data/masks/`.
Each scene folder should contain:
- `scene_HH/imagery_HH.tif`
- `scene_HV/imagery_HV.tif`
- Metadata XML file

```bash
# Build preprocessed dataset and splits
python preprocessing/dataset_builder.py --sensor cband --input data/raw/cband --output data/processed/cband
python scripts/generate_splits.py --processed_dir data/processed/cband --masks_dir data/masks
```

### 3. Train Teacher Model (C-Band)
```bash
python training/train_teacher.py --config configs/teacher_cband.yaml
```

### 4. Prepare S-Band Data & Run Distillation
```bash
python preprocessing/dataset_builder.py --sensor sband --input data/raw/sband --output data/processed/sband
python training/train_student.py --config configs/student_sband.yaml
```

### 5. Evaluate
```bash
# Evaluate teacher on C-Band test set
python evaluation/evaluate.py --model teacher --checkpoint weights/teacher/best_model.pth --config configs/teacher_cband.yaml

# Evaluate student on S-Band test set  
python evaluation/evaluate.py --model student --checkpoint weights/student/best_model.pth --config configs/student_sband.yaml
```

### 6. Full-Scene Inference
```bash
python inference/infer_scene.py \
    --scene data/raw/sband/my_scene \
    --checkpoint weights/student/best_model.pth \
    --config configs/student_sband.yaml \
    --output results/my_scene_water_mask.tif \
    --multi_pass 3
```

---

## Hyperparameters (Exact from Reference Paper)

| Parameter | Teacher (C-Band) | Student (S-Band) |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning Rate | 6e-5 | 1e-5 |
| Weight Decay | 0.01 | 0.01 |
| β₁, β₂ | 0.9, 0.999 | 0.9, 0.999 |
| Batch Size (per GPU) | 4 | 4 |
| Gradient Accumulation | 4 | 4 |
| Epochs | 50 | 30 |
| Mixed Precision | fp16 | fp16 |
| Patch Size | 1024×1024 | 1024×1024 |
| Normalization | 1%-99% percentile | 1%-99% percentile |
| Loss | Cross-Entropy | CE + KL + Feature |
| Ignore Index | 255 | 255 |
| KD Temperature | — | 4.0 |
| KD α (task loss) | — | 0.4 |
| KD β (soft label) | — | 0.3 |
| KD γ (feature) | — | 0.3 |

---

## Input Channel Adaptation

The original SegFormer (ADE20K pretrained) uses 4 input channels (RGB + NIR). For 2-channel SAR (HH, HV):

- **First convolution layer replaced** with a new 2→embed_dim conv
- **Channels 1-2**: Initialized by averaging the 4 pretrained RGB+NIR weights → 2 SAR channels
- **Strategy**: Mean pooling of pretrained weights along channel dim

---

## Data Sources

| Source | Type | Access |
|---|---|---|
| Sentinel-1 | C-Band SAR (5.4 GHz) | [Copernicus Open Access Hub](https://scihub.copernicus.eu/) |
| EOS-04 (RISAT-1A) | C-Band SAR (5.35 GHz) | [ISRO MOSDAC / NRSC Bhuvan](https://bhuvan.nrsc.gov.in/) |
| S1S2-Water Dataset | SAR + Optical water masks | [IEEE DataPort](https://ieee-dataport.org/) |
| NISAR | S-Band SAR (3.2 GHz) | [NASA NISAR Portal](https://nisar.jpl.nasa.gov/) |
| Copernicus DEM | 30m elevation | [Copernicus Land Service](https://land.copernicus.eu/) |

---

## Citation

Based on the methodology from:
> Kadapala, B.K.R., Hakeem, K.A., Cheruvupally, S.K. et al. "A Connected Pixels Based Approach for Surface Water Layer Extraction from EOS-04 Medium Resolution ScanSAR (MRS) Data." J Indian Soc Remote Sens 52, 2727–2737 (2024).
#   M L - m o d a l 
 
 