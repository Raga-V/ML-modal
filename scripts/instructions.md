# Instructions — NISAR S-Band Water Segmentation Project
## How to Prepare Data and Run the Full Pipeline

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Environment Setup](#2-environment-setup)
3. [Data Preparation — ZIP Dataset Splitting](#3-data-preparation--zip-dataset-splitting)
   - [Supported ZIP Layouts](#supported-zip-layouts)
   - [Quick Start Examples](#quick-start-examples)
   - [All Options Reference](#all-options-reference)
   - [Output Files Explained](#output-files-explained)
4. [Preprocessing Pipeline](#4-preprocessing-pipeline)
5. [Teacher Model Training (C-Band)](#5-teacher-model-training-c-band)
6. [Student Fine-Tuning via Knowledge Distillation (S-Band)](#6-student-fine-tuning-via-knowledge-distillation-s-band)
7. [Evaluation](#7-evaluation)
8. [Full-Scene Inference](#8-full-scene-inference)
9. [One-Click Pipeline (Windows)](#9-one-click-pipeline-windows)
10. [Troubleshooting](#10-troubleshooting)
11. [Directory Reference](#11-directory-reference)

---

## 1. Project Overview

This project trains a **SegFormer-B0 teacher model** on C-Band SAR data
(Sentinel-1 + EOS-04) to match the reference paper accuracy:

| Metric | Target | Paper (SegFormer-B0) |
|---|---|---|
| Water IoU | ≥ 0.9580 | 0.9580 |
| Overall Accuracy | ≥ 0.9937 | 0.9937 |
| Producer's Accuracy | ≥ 0.9742 | 0.9742 |
| Avg Inference Time | ≤ 0.025 s/patch | 0.0237 s/patch |

The teacher is then used to **distill knowledge** into a student model
fine-tuned on **NISAR S-Band data** (full KD: soft labels + feature
alignment + attention transfer).

---

## 2. Environment Setup

### Requirements

- Python 3.9+
- CUDA-capable GPU (≥ 8 GB VRAM recommended for 1024 × 1024 patches)
- GDAL installed (required for GeoTIFF I/O)

### Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows GDAL tip:** Install GDAL via OSGeo4W or use a pre-built wheel:
> ```
> pip install GDAL==3.4.3 --find-links https://girder.github.io/large_image_wheels
> ```

### Download pre-trained SegFormer weights

Weights download automatically on first run. To pre-cache them manually:

```python
python -c "
from transformers import SegformerForSemanticSegmentation
SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512')
SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b1-finetuned-ade-512-512')
print('Weights cached.')
"
```

---

## 3. Data Preparation — ZIP Dataset Splitting

### Overview

Use **`scripts/split_zip_dataset.py`** to:

1. **Extract** one or more `.zip` archives automatically
2. **Detect** the ZIP layout (scene folders vs patch TIFs)
3. **Split** scenes/patches into **Train / Val / Test** sets
4. **Copy** files into `data/raw/{sensor}/train|val|test/`
5. **Write** split text files to `data/splits/`

---

### Supported ZIP Layouts

The script auto-detects the layout. Three layouts are supported:

#### Layout A — Scene folders (most common for EOS-04 / Sentinel-1)

```
dataset.zip
├── SCENE_0001/
│   ├── scene_HH/
│   │   └── imagery_HH.tif
│   ├── scene_HV/
│   │   └── imagery_HV.tif
│   └── metadata.xml
├── SCENE_0002/
│   └── ...
└── masks/                      ← optional
    ├── SCENE_0001_mask.tif
    └── SCENE_0002_mask.tif
```

Use `--mode scene` (default).

#### Layout B — Pre-extracted patch TIFs

```
patches.zip
├── images/
│   ├── scene001_r00000_c00000.tif
│   ├── scene001_r00000_c01024.tif
│   └── ...
└── masks/
    ├── scene001_r00000_c00000.tif
    └── ...
```

Use `--mode patch`.

#### Layout C — Multiple ZIPs in a directory

```
zips/
├── india_monsoon_2023.zip
├── eos04_mrs_2024.zip
└── nisar_sband_q1_2025.zip
```

Use `--zip_dir zips/` instead of `--zip`.

---

### Quick Start Examples

#### Example 1 — Single ZIP, default 70/15/15 split

```bash
python scripts/split_zip_dataset.py \
    --zip    data/raw/eos04_scenes.zip \
    --output data/raw/cband \
    --sensor cband
```

#### Example 2 — Custom ratios (80/10/10)

```bash
python scripts/split_zip_dataset.py \
    --zip         data/raw/eos04_scenes.zip \
    --output      data/raw/cband \
    --sensor      cband \
    --train_ratio 0.80 \
    --val_ratio   0.10 \
    --test_ratio  0.10
```

#### Example 3 — Multiple ZIPs combined

```bash
python scripts/split_zip_dataset.py \
    --zip_dir data/raw/cband_zips \
    --output  data/raw/cband \
    --sensor  cband \
    --seed    123
```

#### Example 4 — Patch-level split with water stratification

```bash
python scripts/split_zip_dataset.py \
    --zip      data/processed/cband/patches.zip \
    --output   data/processed/cband \
    --sensor   cband \
    --mode     patch \
    --stratify
```

> `--stratify` groups patches by water content and splits each group
> separately, keeping the water/no-water ratio equal across splits.

#### Example 5 — NISAR S-Band fine-tuning split

```bash
python scripts/split_zip_dataset.py \
    --zip         data/raw/nisar_sband.zip \
    --output      data/raw/sband \
    --sensor      sband \
    --train_ratio 0.65 \
    --val_ratio   0.20 \
    --test_ratio  0.15 \
    --seed        0
```

#### Example 6 — Dry run (preview only, nothing written)

```bash
python scripts/split_zip_dataset.py \
    --zip     data/raw/eos04_scenes.zip \
    --output  data/raw/cband \
    --sensor  cband \
    --dry_run
```

#### Example 7 — Skip extraction (data already extracted)

```bash
python scripts/split_zip_dataset.py \
    --zip        data/raw/eos04_scenes.zip \
    --output     data/raw/cband \
    --sensor     cband \
    --no_extract
```

---

### All Options Reference

| Argument | Default | Description |
|---|---|---|
| `--zip` | — | Path to a single `.zip` file **(required unless --zip_dir)** |
| `--zip_dir` | — | Directory with multiple `.zip` files **(required unless --zip)** |
| `--output` | — | Root output directory **(required)** |
| `--sensor` | `cband` | `cband` or `sband` — used as prefix for split files |
| `--mode` | `scene` | `scene` or `patch` split granularity |
| `--train_ratio` | `0.70` | Training fraction |
| `--val_ratio` | `0.15` | Validation fraction |
| `--test_ratio` | auto | Test fraction (auto = 1 − train − val) |
| `--seed` | `42` | Random seed for reproducibility |
| `--stratify` | off | Split within water/no-water groups separately |
| `--copy` | off | Copy files (auto-enabled on Windows) |
| `--no_extract` | off | Skip ZIP extraction |
| `--dry_run` | off | Preview actions without touching disk |
| `--splits_dir` | `data/splits` | Directory for `.txt` split files |
| `--extract_dir` | `<output>/.extracted` | Temporary extraction directory |
| `--masks_subdir` | `masks` | Sub-directory name for masks inside ZIP |
| `--images_subdir` | `images` | Sub-directory name for images (patch mode) |

---

### Output Files Explained

After running the script:

```
data/raw/cband/
├── train/
│   ├── SCENE_0001/          ← copied scene folders
│   ├── SCENE_0007/
│   └── ...
├── val/
│   ├── SCENE_0003/
│   └── ...
└── test/
    ├── SCENE_0005/
    └── ...

data/splits/
├── cband_train.txt           ← one scene/patch ID per line
├── cband_val.txt
├── cband_test.txt
├── cband_split_stats.json    ← counts and percentages
└── cband_split_manifest.json ← full item → split mapping

logs/
└── split_zip_dataset.log     ← full run log
```

**`cband_split_stats.json` example:**
```json
{
  "prefix": "cband",
  "timestamp": "2025-07-21T05:00:00Z",
  "total": 120,
  "train": 84,
  "val": 18,
  "test": 18,
  "train_pct": 70.0,
  "val_pct": 15.0,
  "test_pct": 15.0
}
```

---

## 4. Preprocessing Pipeline

After splitting, run the full preprocessing pipeline on each set:

```bash
# Preprocess C-Band training data (EOS-04 L2A)
python preprocessing/dataset_builder.py \
    --sensor   cband \
    --input    data/raw/cband/train \
    --output   data/processed/cband \
    --masks_dir data/masks \
    --patch_size 1024 \
    --stride   512 \
    --l2_level l2a

# For EOS-04 L2B scenes, use:
#     --l2_level l2b

# For Sentinel-1 VV/VH scenes, use:
#     --sensor cband_s1
```

This performs:

| Step | Details |
|---|---|
| Noise removal | 5×5 median filter on HH and HV bands (from paper) |
| Backscatter | Sigma Naught / Beta Naught / Gamma Naught conversion |
| Normalization | Per-scene 1%–99% percentile clipping → [0, 1] |
| Patch extraction | 1024×1024 overlapping patches (stride=512) |
| Manifest | Writes `patch_manifest.json` to the output folder |

---

## 5. Teacher Model Training (C-Band)

```bash
python training/train_teacher.py --config configs/teacher_cband.yaml
```

**Key paper-exact hyperparameters (in `configs/teacher_cband.yaml`):**

| Parameter | Value |
|---|---|
| Model | SegFormer-B0 (`nvidia/segformer-b0-finetuned-ade-512-512`) |
| Optimizer | AdamW, LR = 6×10⁻⁵, weight decay = 0.01 |
| Epochs | 50 |
| Batch size | 4 per GPU |
| Gradient accumulation | 4 steps (effective batch = 16) |
| Mixed precision | IEEE fp16 |
| Loss | Cross-Entropy, ignore_index=255 |
| Best model metric | Water IoU |

**Monitor training:**
```bash
tensorboard --logdir runs/teacher
```

**Override options:**
```bash
# Use SegFormer-B1 instead
python training/train_teacher.py --config configs/teacher_cband.yaml --variant b1

# Quick debug (2 epochs only)
python training/train_teacher.py --config configs/teacher_cband.yaml --debug

# Resume from checkpoint
python training/train_teacher.py --config configs/teacher_cband.yaml \
    --resume weights/teacher/epoch_025.pth
```

Checkpoint saved to: `weights/teacher/best_model.pth`

---

## 6. Student Fine-Tuning via Knowledge Distillation (S-Band)

> Requires: `weights/teacher/best_model.pth` from Step 5.

First preprocess S-Band data:
```bash
python preprocessing/dataset_builder.py \
    --sensor   sband \
    --input    data/raw/sband/train \
    --output   data/processed/sband \
    --masks_dir data/masks/sband

python scripts/split_zip_dataset.py \
    --zip    data/raw/nisar_sband.zip \
    --output data/raw/sband \
    --sensor sband
```

Then run distillation:
```bash
python training/train_student.py --config configs/student_sband.yaml
```

**Full KD loss formula:**

```
L_total = 0.4 × L_task  +  0.3 × L_soft_KD  +  0.3 × (L_feature + 0.1 × L_attention)
```

| Component | Type | Weight |
|---|---|---|
| Task loss | Cross-Entropy on ground truth | α = 0.4 |
| Soft-label KD | KL-divergence (temperature T=4) | β = 0.3 |
| Feature alignment | MSE on all 4 encoder stages (L2-normalised) | γ = 0.3 |
| Attention transfer | L2 on mean attention maps | λ = 0.1 |

Checkpoint saved to: `weights/student/best_model.pth`

---

## 7. Evaluation

```bash
# Teacher on C-Band test set
python evaluation/evaluate.py \
    --model      teacher \
    --checkpoint weights/teacher/best_model.pth \
    --config     configs/teacher_cband.yaml \
    --multi_pass 1

# Teacher with 3-pass TTA (Table 3 in paper)
python evaluation/evaluate.py \
    --model      teacher \
    --checkpoint weights/teacher/best_model.pth \
    --config     configs/teacher_cband.yaml \
    --multi_pass 3

# Student on S-Band test set
python evaluation/evaluate.py \
    --model      student \
    --checkpoint weights/student/best_model.pth \
    --config     configs/student_sband.yaml
```

Results saved to `results/teacher/` and `results/student/`.

---

## 8. Full-Scene Inference

Run inference on a complete NISAR scene (not patches):

```bash
python inference/infer_scene.py \
    --scene      data/raw/sband/my_nisar_scene \
    --checkpoint weights/student/best_model.pth \
    --config     configs/student_sband.yaml \
    --output     results/my_scene_water_mask.tif \
    --sensor     sband \
    --multi_pass 1
```

The script:
1. Runs preprocessing on the raw scene automatically
2. Tiles into 1024×1024 overlapping patches
3. Runs the model on each patch
4. Stitches patches back with **Gaussian-weighted blending** (no seam artefacts)
5. Writes a GeoTIFF water mask with correct spatial reference

---

## 9. One-Click Pipeline (Windows)

```bat
scripts\run_full_pipeline.bat
```

This runs all steps end-to-end:
1. Install dependencies
2. Preprocess C-Band
3. Train teacher
4. Evaluate teacher
5. Preprocess S-Band
6. Run KD distillation
7. Evaluate student

---

## 10. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `gdal not found` | GDAL not installed | `pip install GDAL` or use OSGeo4W |
| `CUDA out of memory` | Patch size too large | Reduce `patch_size` to `512` in YAML |
| `No scenes discovered` | Wrong ZIP layout | Use `--dry_run` to inspect; try `--mode patch` |
| `symlink error` (Windows) | No developer mode | Add `--copy` flag |
| `Ratios don't sum to 1.0` | Floating point | Provide explicit `--test_ratio` |
| `teacher checkpoint not found` | Missing weights | Run teacher training first |
| `Water IoU below target` | Not enough training data | Check data quality; increase epochs |
| `split_manifest.json empty` | ZIP has no TIF files | Verify ZIP contains `.tif` scene data |

---

## 11. Directory Reference

```
d:\Gowtami_ISRO\ML Model\
│
├── configs/                 ← YAML hyperparameter configs
│   ├── teacher_cband.yaml   ← Teacher training (exact paper settings)
│   ├── student_sband.yaml   ← Student KD fine-tuning
│   └── distillation.yaml    ← KD component weights
│
├── data/
│   ├── raw/cband/           ← C-Band raw scenes (EOS-04, Sentinel-1)
│   │   ├── train/           ← Created by split_zip_dataset.py
│   │   ├── val/
│   │   └── test/
│   ├── raw/sband/           ← NISAR S-Band scenes
│   ├── processed/           ← Normalised 1024×1024 patch TIFs + manifests
│   ├── masks/               ← Water reference masks
│   └── splits/              ← train/val/test .txt files
│
├── preprocessing/           ← Preprocessing modules (noise, backscatter, patch)
├── models/                  ← SegFormer adapter, KD model, losses
├── datasets/                ← PyTorch Dataset + augmentation
├── training/                ← Trainer, callbacks, train_teacher/student scripts
├── evaluation/              ← Metrics, evaluate.py, visualize.py
├── inference/               ← Full-scene inference + Gaussian patch stitching
│
├── scripts/
│   ├── split_zip_dataset.py ← ★ ZIP dataset splitter (this guide)
│   ├── generate_splits.py   ← Splits from pre-built patch manifest
│   ├── download_sentinel1.py
│   ├── download_nisar_proxy.py
│   └── run_full_pipeline.bat
│
├── weights/
│   ├── teacher/best_model.pth   ← Best C-Band teacher checkpoint
│   └── student/best_model.pth   ← Best S-Band student checkpoint
│
├── runs/                    ← TensorBoard logs
├── results/                 ← Evaluation JSON + inference TIFs
└── logs/                    ← Training and split logs
```
