# Student Model Weights (NISAR S-Band KD)
# =========================================
# Best student checkpoint saved here by train_student.py:
#   best_model.pth        — Best Water IoU checkpoint on S-Band
#   latest.pth            — Latest epoch checkpoint
#   training_history.json — Training metrics per epoch
#   config.yaml           — Training configuration used
#
# To train (requires teacher checkpoint):
#   python training/train_student.py --config configs/student_sband.yaml
#
# To evaluate:
#   python evaluation/evaluate.py --model student --checkpoint weights/student/best_model.pth --config configs/student_sband.yaml
#
# To infer on new NISAR scene:
#   python inference/infer_scene.py --scene data/raw/sband/new_scene --checkpoint weights/student/best_model.pth --config configs/student_sband.yaml --output results/water_mask.tif
