"""
Loss Functions for SAR Water Segmentation and Knowledge Distillation

Losses implemented:
    1. CrossEntropyLoss — primary task loss (paper: CE only, ignore_index=255)
    2. DiceLoss — soft dice for binary segmentation
    3. CombinedLoss — weighted CE + Dice
    4. KDSoftLoss — KL-divergence on temperature-scaled soft labels
    5. FeatureAlignmentLoss — MSE/L2 between teacher-student feature maps
    6. AttentionTransferLoss — L2 on normalized attention maps
    7. FullKDLoss — Total loss: α*task + β*soft_KD + γ*(feature + λ*attention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Cross-Entropy Loss (Teacher — exact paper setup)
# ──────────────────────────────────────────────────────────────────────────────

class SegmentationCELoss(nn.Module):
    """
    Pixel-wise Cross-Entropy Loss for binary water segmentation.

    From paper:
        - ignore_index = 255 (void/nodata pixels)
        - reduction = 'mean' (averaged over all valid pixels)
        - class_weights = None (uniform)
    """

    def __init__(
        self,
        ignore_index: int = 255,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
        )

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: (B, C, H, W) — raw model output (may need upsampling)
            labels: (B, H, W) — integer class labels

        Returns:
            Scalar loss
        """
        # Upsample logits to match label resolution if needed
        if logits.shape[-2:] != labels.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=labels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return self.criterion(logits, labels.long())


# ──────────────────────────────────────────────────────────────────────────────
# 2. Dice Loss
# ──────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.
    Helps with class imbalance (water vs non-water).
    """

    def __init__(
        self,
        smooth: float = 1.0,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: (B, C, H, W)
            labels: (B, H, W)

        Returns:
            Scalar dice loss (1 - dice_score)
        """
        if logits.shape[-2:] != labels.shape[-2:]:
            logits = F.interpolate(
                logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
            )

        probs = F.softmax(logits, dim=1)

        # Get water class probability (class index 1)
        water_prob = probs[:, 1, :, :]  # (B, H, W)

        # Create target for water class, masking ignore pixels
        valid_mask = labels != self.ignore_index
        target = (labels == 1).float()

        water_prob = water_prob * valid_mask.float()
        target = target * valid_mask.float()

        intersection = (water_prob * target).sum()
        union = water_prob.sum() + target.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


# ──────────────────────────────────────────────────────────────────────────────
# 3. Combined CE + Dice
# ──────────────────────────────────────────────────────────────────────────────

class CombinedSegLoss(nn.Module):
    """Weighted combination of CE and Dice losses."""

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.ce = SegmentationCELoss(ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, labels)
        dice_loss = self.dice(logits, labels)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


# ──────────────────────────────────────────────────────────────────────────────
# 4. Knowledge Distillation — Soft Label Loss (KL Divergence)
# ──────────────────────────────────────────────────────────────────────────────

class KDSoftLoss(nn.Module):
    """
    Soft-label Knowledge Distillation loss using KL-Divergence.

    Computes: KL(student_soft || teacher_soft)
    where soft = softmax(logits / temperature)

    High temperature → softer distributions → more "dark knowledge"
    """

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.temperature = temperature
        self.kl_loss = nn.KLDivLoss(reduction="batchmean", log_target=False)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            student_logits: (B, C, H, W) student raw logits
            teacher_logits: (B, C, H, W) teacher raw logits (no grad)

        Returns:
            KD loss scaled by T²
        """
        # Upsample student to teacher resolution if needed
        if student_logits.shape != teacher_logits.shape:
            student_logits = F.interpolate(
                student_logits,
                size=teacher_logits.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=1)
        teacher_soft = F.softmax(teacher_logits / T, dim=1)

        # Reshape to (B*H*W, C) for KL loss
        B, C, H, W = student_soft.shape
        student_flat = student_soft.permute(0, 2, 3, 1).reshape(-1, C)
        teacher_flat = teacher_soft.permute(0, 2, 3, 1).reshape(-1, C)

        # T² scaling is standard in KD literature (Hinton et al., 2015)
        return self.kl_loss(student_flat, teacher_flat) * (T ** 2)


# ──────────────────────────────────────────────────────────────────────────────
# 5. Feature Alignment Loss
# ──────────────────────────────────────────────────────────────────────────────

class FeatureAlignmentLoss(nn.Module):
    """
    Feature-level alignment between teacher and student encoder stages.

    Minimizes MSE between normalized feature maps from corresponding
    SegFormer encoder stages (0-3).
    """

    def __init__(
        self,
        normalize: bool = True,
        loss_type: str = "mse",
    ):
        super().__init__()
        self.normalize = normalize
        self.loss_type = loss_type

    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
        adapters: Optional[nn.ModuleList] = None,
    ) -> torch.Tensor:
        """
        Args:
            student_features: List of student feature tensors per stage
            teacher_features: List of teacher feature tensors per stage (no grad)
            adapters: Optional 1×1 conv adapters to align channel dimensions

        Returns:
            Mean feature alignment loss across all stages
        """
        assert len(student_features) == len(teacher_features), \
            "Mismatch in number of stages"

        total_loss = torch.tensor(0.0, device=student_features[0].device)

        for i, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
            # Apply adapter if provided
            if adapters is not None:
                s_feat = adapters[i](s_feat)

            # Resize student to teacher spatial resolution if needed
            if s_feat.shape[-2:] != t_feat.shape[-2:]:
                s_feat = F.interpolate(
                    s_feat, size=t_feat.shape[-2:], mode="bilinear", align_corners=False
                )

            if self.normalize:
                s_feat = F.normalize(s_feat.flatten(2), p=2, dim=-1).reshape_as(s_feat)
                t_feat = F.normalize(t_feat.flatten(2), p=2, dim=-1).reshape_as(t_feat)

            if self.loss_type == "mse":
                stage_loss = F.mse_loss(s_feat, t_feat.detach())
            elif self.loss_type == "l1":
                stage_loss = F.l1_loss(s_feat, t_feat.detach())
            else:
                stage_loss = F.mse_loss(s_feat, t_feat.detach())

            total_loss = total_loss + stage_loss

        return total_loss / len(student_features)


# ──────────────────────────────────────────────────────────────────────────────
# 6. Attention Transfer Loss
# ──────────────────────────────────────────────────────────────────────────────

class AttentionTransferLoss(nn.Module):
    """
    Attention map transfer from teacher to student.

    AT loss: ||A_s / ||A_s||_2 - A_t / ||A_t||_2||_2
    where A = mean of attention heads across heads dimension.
    """

    def __init__(self, pool_heads: str = "mean"):
        super().__init__()
        self.pool_heads = pool_heads

    def _pool_attention(self, attn: torch.Tensor) -> torch.Tensor:
        """Pool multi-head attention to single map."""
        # attn: (B, num_heads, seq_len, seq_len) or (B, num_heads, H, W)
        if self.pool_heads == "mean":
            return attn.mean(dim=1)  # (B, seq_len, seq_len)
        elif self.pool_heads == "max":
            return attn.max(dim=1).values
        return attn.mean(dim=1)

    def forward(
        self,
        student_attentions: List[torch.Tensor],
        teacher_attentions: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Args:
            student_attentions: List of student attention tensors per stage
            teacher_attentions: List of teacher attention tensors per stage

        Returns:
            Mean attention transfer loss
        """
        total_loss = torch.tensor(0.0, device=student_attentions[0].device)
        n = min(len(student_attentions), len(teacher_attentions))

        for i in range(n):
            s_att = self._pool_attention(student_attentions[i])
            t_att = self._pool_attention(teacher_attentions[i])

            if s_att.shape != t_att.shape:
                s_att = F.interpolate(
                    s_att.unsqueeze(1), size=t_att.shape[-2:],
                    mode="bilinear", align_corners=False
                ).squeeze(1)

            # Normalize and compute L2
            s_norm = F.normalize(s_att.flatten(1), p=2, dim=1)
            t_norm = F.normalize(t_att.flatten(1), p=2, dim=1)
            total_loss = total_loss + F.mse_loss(s_norm, t_norm.detach())

        return total_loss / n


# ──────────────────────────────────────────────────────────────────────────────
# 7. Full KD Loss (total = α*task + β*soft + γ*(feature + λ_att*attention))
# ──────────────────────────────────────────────────────────────────────────────

class FullKDLoss(nn.Module):
    """
    Full Knowledge Distillation Loss combining:
        - Task loss (CE on hard labels)
        - Soft label KD (KL-divergence)
        - Feature alignment (MSE on encoder stages)
        - Attention transfer (L2 on attention maps)

    Total: L = α*L_task + β*L_soft + γ*(L_feat + λ_att*L_att)
    """

    def __init__(
        self,
        alpha: float = 0.4,      # Task loss weight
        beta: float = 0.3,       # Soft KD weight
        gamma: float = 0.3,      # Feature + attention weight
        lambda_att: float = 0.1, # Attention weight within γ budget
        temperature: float = 4.0,
        ignore_index: int = 255,
        normalize_features: bool = True,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lambda_att = lambda_att

        self.task_loss = SegmentationCELoss(ignore_index=ignore_index)
        self.kd_loss = KDSoftLoss(temperature=temperature)
        self.feat_loss = FeatureAlignmentLoss(normalize=normalize_features)
        self.att_loss = AttentionTransferLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_features: Optional[List[torch.Tensor]] = None,
        teacher_features: Optional[List[torch.Tensor]] = None,
        student_attentions: Optional[List[torch.Tensor]] = None,
        teacher_attentions: Optional[List[torch.Tensor]] = None,
        feature_adapters: Optional[nn.ModuleList] = None,
    ) -> dict:
        """
        Args:
            student_logits: (B, C, H', W') student raw logits
            teacher_logits: (B, C, H', W') teacher raw logits (no grad)
            labels: (B, H, W) ground truth masks
            student_features: List of 4 student encoder features (optional)
            teacher_features: List of 4 teacher encoder features (optional)
            student_attentions: List of student attention maps (optional)
            teacher_attentions: List of teacher attention maps (optional)
            feature_adapters: Optional channel-alignment conv modules

        Returns:
            Dict with 'total', 'task', 'kd_soft', 'feat', 'att' losses
        """
        loss_dict = {}

        # 1. Task loss
        L_task = self.task_loss(student_logits, labels)
        loss_dict["task"] = L_task

        # 2. Soft KD loss
        L_soft = self.kd_loss(student_logits, teacher_logits.detach())
        loss_dict["kd_soft"] = L_soft

        # 3. Feature alignment loss
        L_feat = torch.tensor(0.0, device=student_logits.device)
        if student_features is not None and teacher_features is not None:
            L_feat = self.feat_loss(student_features, teacher_features, feature_adapters)
        loss_dict["feat"] = L_feat

        # 4. Attention transfer loss
        L_att = torch.tensor(0.0, device=student_logits.device)
        if student_attentions is not None and teacher_attentions is not None:
            L_att = self.att_loss(student_attentions, teacher_attentions)
        loss_dict["att"] = L_att

        # 5. Total loss
        L_total = (
            self.alpha * L_task
            + self.beta * L_soft
            + self.gamma * (L_feat + self.lambda_att * L_att)
        )
        loss_dict["total"] = L_total

        return loss_dict
