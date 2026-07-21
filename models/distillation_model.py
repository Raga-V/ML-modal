"""
Teacher-Student Knowledge Distillation Wrapper

Wraps teacher (frozen C-Band model) and student (S-Band trainable model)
into a single module for clean forward pass during distillation training.

Full KD:
    - Teacher: frozen SARSegFormer trained on C-Band
    - Student: SARSegFormer being fine-tuned on S-Band
    - Feature adapters: 1×1 convs to align channel dimensions if teacher/student differ
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Tuple
import logging

from models.segformer_adapter import SARSegFormer, build_model
from models.losses import FullKDLoss

logger = logging.getLogger(__name__)


class FeatureAdapter(nn.Module):
    """1×1 Conv + BN adapter to align student→teacher feature dimensions."""

    def __init__(self, student_dim: int, teacher_dim: int):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(student_dim, teacher_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(teacher_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)


class DistillationModel(nn.Module):
    """
    Teacher-Student distillation wrapper.

    Teacher is always frozen. Student is trained to:
        1. Match teacher's soft output distribution (KL-divergence)
        2. Match teacher's intermediate features (MSE on 4 encoder stages)
        3. Match teacher's attention patterns (attention transfer)
        4. Correctly segment S-Band water bodies (CE on hard labels)
    """

    # SegFormer feature dims per stage for each variant
    STAGE_DIMS = {
        "b0": [32, 64, 160, 256],
        "b1": [64, 128, 320, 512],
        "b2": [64, 128, 320, 512],
        "b3": [64, 128, 320, 512],
        "b4": [64, 128, 320, 512],
        "b5": [64, 128, 320, 512],
    }

    def __init__(
        self,
        teacher_variant: str = "b0",
        student_variant: str = "b0",
        teacher_checkpoint: str = "weights/teacher/best_model.pth",
        student_checkpoint: Optional[str] = None,
        num_labels: int = 2,
        in_channels: int = 2,
        alpha: float = 0.4,
        beta: float = 0.3,
        gamma: float = 0.3,
        lambda_att: float = 0.1,
        temperature: float = 4.0,
        ignore_index: int = 255,
        use_feature_adapters: bool = True,
        feature_stages: List[int] = None,
        use_attention_transfer: bool = True,
    ):
        super().__init__()

        self.teacher_variant = teacher_variant
        self.student_variant = student_variant
        self.feature_stages = feature_stages or [0, 1, 2, 3]
        self.use_attention_transfer = use_attention_transfer

        # ── Build teacher ──────────────────────────────────────────────────
        logger.info(f"Building teacher: SegFormer-{teacher_variant.upper()}")
        self.teacher = build_model(
            variant=teacher_variant,
            num_labels=num_labels,
            in_channels=in_channels,
            local_weights=teacher_checkpoint,
        )
        self._freeze_teacher()

        # ── Build student ──────────────────────────────────────────────────
        logger.info(f"Building student: SegFormer-{student_variant.upper()}")
        self.student = build_model(
            variant=student_variant,
            num_labels=num_labels,
            in_channels=in_channels,
            local_weights=student_checkpoint,
        )

        # ── Feature adapters ───────────────────────────────────────────────
        self.feature_adapters = None
        if use_feature_adapters and teacher_variant != student_variant:
            teacher_dims = self.STAGE_DIMS[teacher_variant]
            student_dims = self.STAGE_DIMS[student_variant]

            adapters = []
            for s_dim, t_dim in zip(student_dims, teacher_dims):
                if s_dim != t_dim:
                    adapters.append(FeatureAdapter(s_dim, t_dim))
                else:
                    adapters.append(nn.Identity())
            self.feature_adapters = nn.ModuleList(adapters)
            logger.info("Feature adapters built for dimension alignment")

        # ── Loss ──────────────────────────────────────────────────────────
        self.criterion = FullKDLoss(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            lambda_att=lambda_att,
            temperature=temperature,
            ignore_index=ignore_index,
        )

    def _freeze_teacher(self) -> None:
        """Freeze all teacher parameters."""
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
        logger.info("Teacher model frozen")

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        training: bool = True,
    ) -> Dict:
        """
        Full distillation forward pass.

        Args:
            pixel_values: (B, C, H, W) SAR patches
            labels: (B, H, W) ground truth masks (required during training)
            training: If True, computes full loss. If False, returns only student prediction.

        Returns:
            Dict containing:
                'student_logits': student raw output
                'teacher_logits': teacher raw output (detached)
                'loss_dict': dict of all loss components (if training=True)
                'prediction': (B, H, W) argmax prediction
        """
        results = {}

        # ── Teacher forward (no grad) ──────────────────────────────────────
        with torch.no_grad():
            teacher_out = self.teacher.model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                output_attentions=self.use_attention_transfer,
            )
            teacher_logits = teacher_out.logits
            teacher_features = list(teacher_out.hidden_states) if teacher_out.hidden_states else None
            teacher_attentions = list(teacher_out.attentions) if (
                self.use_attention_transfer and teacher_out.attentions
            ) else None

        results["teacher_logits"] = teacher_logits.detach()

        # ── Student forward ────────────────────────────────────────────────
        student_out = self.student.model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            output_attentions=self.use_attention_transfer,
        )
        student_logits = student_out.logits
        student_features = list(student_out.hidden_states) if student_out.hidden_states else None
        student_attentions = list(student_out.attentions) if (
            self.use_attention_transfer and student_out.attentions
        ) else None

        results["student_logits"] = student_logits

        # ── Compute loss ───────────────────────────────────────────────────
        if training and labels is not None:
            # Select requested feature stages
            s_feats = [student_features[i] for i in self.feature_stages] if student_features else None
            t_feats = [teacher_features[i] for i in self.feature_stages] if teacher_features else None
            adapters = (
                nn.ModuleList([self.feature_adapters[i] for i in self.feature_stages])
                if self.feature_adapters else None
            )

            loss_dict = self.criterion(
                student_logits=student_logits,
                teacher_logits=teacher_logits.detach(),
                labels=labels,
                student_features=s_feats,
                teacher_features=t_feats,
                student_attentions=student_attentions,
                teacher_attentions=teacher_attentions,
                feature_adapters=adapters,
            )
            results["loss_dict"] = loss_dict

        # ── Prediction ────────────────────────────────────────────────────
        with torch.no_grad():
            upsampled = F.interpolate(
                student_logits,
                size=pixel_values.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            results["prediction"] = upsampled.argmax(dim=1)

        return results

    def get_student(self) -> SARSegFormer:
        """Return the student model (for inference)."""
        return self.student

    def parameters_to_optimize(self):
        """Return only student (+ adapter) parameters for optimizer."""
        params = list(self.student.parameters())
        if self.feature_adapters is not None:
            params += list(self.feature_adapters.parameters())
        return params
