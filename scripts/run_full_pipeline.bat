@echo off
REM ============================================================
REM  NISAR Water Segmentation — Full End-to-End Pipeline
REM  Run this from the project root: d:\Gowtami_ISRO\ML Model\
REM ============================================================

echo.
echo ╔══════════════════════════════════════════════════════════╗
echo ║   NISAR S-Band Water Segmentation Pipeline              ║
echo ║   Teacher (C-Band) → Knowledge Distillation → S-Band    ║
echo ╚══════════════════════════════════════════════════════════╝
echo.

REM ── Step 0: Install dependencies ──────────────────────────────
echo [STEP 0] Installing Python dependencies...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo ERROR: pip install failed. Check requirements.txt
    pause
    exit /b 1
)
echo   ✓ Dependencies installed

REM ── Step 1: Preprocess C-Band data ───────────────────────────
echo.
echo [STEP 1] Preprocessing C-Band SAR data (EOS-04 + Sentinel-1)...
python preprocessing\dataset_builder.py ^
    --sensor cband ^
    --input data\raw\cband ^
    --output data\processed\cband ^
    --masks_dir data\masks ^
    --patch_size 1024 ^
    --stride 512 ^
    --l2_level l2a
if errorlevel 1 (
    echo ERROR: C-Band preprocessing failed.
    pause
    exit /b 1
)
echo   ✓ C-Band preprocessing complete

REM ── Step 2: Generate C-Band splits ───────────────────────────
echo.
echo [STEP 2] Generating C-Band train/val/test splits...
python scripts\generate_splits.py ^
    --manifest data\processed\cband\patch_manifest.json ^
    --splits_dir data\splits ^
    --prefix cband ^
    --val_ratio 0.15 ^
    --test_ratio 0.10 ^
    --seed 42
if errorlevel 1 (
    echo ERROR: Split generation failed.
    pause
    exit /b 1
)
echo   ✓ Splits generated: data\splits\cband_*.txt

REM ── Step 3: Train Teacher Model ──────────────────────────────
echo.
echo [STEP 3] Training Teacher Model (SegFormer-B0 on C-Band)...
echo   Target: Water IoU >= 0.9580 (paper benchmark)
python training\train_teacher.py --config configs\teacher_cband.yaml
if errorlevel 1 (
    echo ERROR: Teacher training failed.
    pause
    exit /b 1
)
echo   ✓ Teacher training complete. Checkpoint: weights\teacher\best_model.pth

REM ── Step 4: Evaluate Teacher ─────────────────────────────────
echo.
echo [STEP 4] Evaluating Teacher on C-Band test set...
python evaluation\evaluate.py ^
    --model teacher ^
    --checkpoint weights\teacher\best_model.pth ^
    --config configs\teacher_cband.yaml ^
    --multi_pass 1
echo.
echo   (Multi-pass evaluation)
python evaluation\evaluate.py ^
    --model teacher ^
    --checkpoint weights\teacher\best_model.pth ^
    --config configs\teacher_cband.yaml ^
    --multi_pass 3
echo   ✓ Teacher evaluation complete. Results: results\teacher\

REM ── Step 5: Preprocess S-Band data ───────────────────────────
echo.
echo [STEP 5] Preprocessing NISAR S-Band data...
python preprocessing\dataset_builder.py ^
    --sensor sband ^
    --input data\raw\sband ^
    --output data\processed\sband ^
    --masks_dir data\masks\sband ^
    --patch_size 1024 ^
    --stride 512
if errorlevel 1 (
    echo ERROR: S-Band preprocessing failed.
    pause
    exit /b 1
)
echo   ✓ S-Band preprocessing complete

REM ── Step 6: Generate S-Band splits ───────────────────────────
echo.
echo [STEP 6] Generating S-Band splits...
python scripts\generate_splits.py ^
    --manifest data\processed\sband\patch_manifest.json ^
    --splits_dir data\splits ^
    --prefix sband ^
    --val_ratio 0.2 ^
    --test_ratio 0.15 ^
    --seed 42
echo   ✓ S-Band splits generated

REM ── Step 7: Knowledge Distillation ───────────────────────────
echo.
echo [STEP 7] Full Knowledge Distillation (C-Band → S-Band)...
echo   Teacher: weights\teacher\best_model.pth (frozen)
echo   Loss: alpha=0.4 (CE) + beta=0.3 (KL-div) + gamma=0.3 (feature+attention)
python training\train_student.py --config configs\student_sband.yaml
if errorlevel 1 (
    echo ERROR: Student KD training failed.
    pause
    exit /b 1
)
echo   ✓ Student training complete. Checkpoint: weights\student\best_model.pth

REM ── Step 8: Evaluate Student ─────────────────────────────────
echo.
echo [STEP 8] Evaluating Student on S-Band test set...
python evaluation\evaluate.py ^
    --model student ^
    --checkpoint weights\student\best_model.pth ^
    --config configs\student_sband.yaml ^
    --multi_pass 1

echo.
echo ╔══════════════════════════════════════════════════════════╗
echo ║   Pipeline Complete!                                     ║
echo ║   Teacher checkpoint : weights\teacher\best_model.pth   ║
echo ║   Student checkpoint : weights\student\best_model.pth   ║
echo ║   Results            : results\                          ║
echo ║   TensorBoard logs   : runs\                             ║
echo ║                                                          ║
echo ║   To view training logs:                                 ║
echo ║     tensorboard --logdir runs\                           ║
echo ╚══════════════════════════════════════════════════════════╝
echo.
pause
