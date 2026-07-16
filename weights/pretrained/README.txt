# Pretrained Weights Directory
# ================================
# HuggingFace model weights are downloaded automatically at runtime via transformers.
# 
# To pre-download manually (recommended for offline/HPC use):
#
#   python -c "
#   from transformers import SegformerForSemanticSegmentation
#   SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512')
#   SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b1-finetuned-ade-512-512')
#   print('Weights cached to HuggingFace cache dir')
#   "
#
# Or set HF_HOME to a custom directory:
#   set HF_HOME=weights/pretrained
#   python -c "from transformers import SegformerForSemanticSegmentation; SegformerForSemanticSegmentation.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512')"
#
# Checkpoints:
#   B0: nvidia/segformer-b0-finetuned-ade-512-512  (3.7M params)
#   B1: nvidia/segformer-b1-finetuned-ade-512-512  (14.0M params)
