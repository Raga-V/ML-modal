# Teacher Model Weights
# ======================
# Best teacher checkpoint saved here by train_teacher.py:
#   best_model.pth       — Best Water IoU checkpoint (paper target: 0.9580)
#   latest.pth           — Latest epoch checkpoint
#   epoch_NNN.pth        — Per-epoch checkpoints (last 5 kept)
#   training_history.json — Training metrics per epoch
#   config.yaml           — Training configuration used
#
# To train:
#   python training/train_teacher.py --config configs/teacher_cband.yaml
#
# To evaluate:
#   python evaluation/evaluate.py --model teacher --checkpoint weights/teacher/best_model.pth --config configs/teacher_cband.yaml
