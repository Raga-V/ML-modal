"""
SegFormer Adapter for 2-Channel SAR Input

Adapts the HuggingFace SegFormer (originally 4-channel ADE20K) to work with
2-channel SAR data (HH, HV).

From the reference paper architecture slides:
    - Model family: SegFormer
    - Variants: B0 (3.7M params), B1 (14M params)
    - Pretrained on: ADE20K
    - Checkpoints:
        B0: nvidia/segformer-b0-finetuned-ade-512-512
        B1: nvidia/segformer-b1-finetuned-ade-512-512
    - Original channels: 4 (RGB + NIR)
    - Adaptation: First convolution layer replaced
    - Weight init:
        Channels 1–2: initialized by averaging 4 pretrained channel weights → 2
        (Mean pooling along channel dimension)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import (
    SegformerForSemanticSegmentation,
    SegformerConfig,
)
from typing import Optional, Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


CHECKPOINT_MAP = {
    "b0": "nvidia/segformer-b0-finetuned-ade-512-512",
    "b1": "nvidia/segformer-b1-finetuned-ade-512-512",
    "b2": "nvidia/segformer-b2-finetuned-ade-512-512",
    "b3": "nvidia/segformer-b3-finetuned-ade-512-512",
    "b4": "nvidia/segformer-b4-finetuned-ade-512-512",
    "b5": "nvidia/segformer-b5-finetuned-ade-640-640",
}

# SegFormer encoder embed dims per variant
EMBED_DIMS = {
    "b0": 32,
    "b1": 64,
    "b2": 64,
    "b3": 64,
    "b4": 64,
    "b5": 64,
}


class SARSegFormer(nn.Module):
    """
    SegFormer adapted for 2-channel SAR input (HH + HV).

    Architecture:
        - MiT (Mix Transformer) encoder with 4 hierarchical stages
        - Lightweight decoder head (All-MLP)
        - Binary output (water / non-water)

    Input: (B, 2, H, W) float32 in [0, 1]
    Output: (B, 2, H/4, W/4) raw logits (upsampled during loss/inference)
    """

    def __init__(
        self,
        variant: str = "b0",
        num_labels: int = 2,
        in_channels: int = 2,
        pretrained_channels: int = 4,
        checkpoint: Optional[str] = None,
        local_weights: Optional[str] = None,
        ignore_mismatched_sizes: bool = True,
    ):
        """
        Args:
            variant: SegFormer variant ('b0' to 'b5')
            num_labels: Number of segmentation classes (2 for water/non-water)
            in_channels: Number of input SAR channels (2: HH, HV)
            pretrained_channels: Original pretrained input channels (4: RGB+NIR)
            checkpoint: HuggingFace checkpoint name (auto-selected from variant if None)
            local_weights: Path to local .pth checkpoint
            ignore_mismatched_sizes: Ignore size mismatches when loading weights
        """
        super().__init__()

        self.variant = variant
        self.num_labels = num_labels
        self.in_channels = in_channels
        self.pretrained_channels = pretrained_channels

        ckpt = checkpoint or CHECKPOINT_MAP.get(variant, CHECKPOINT_MAP["b0"])

        # ── Load pretrained SegFormer ──────────────────────────────────────
        logger.info(f"Loading SegFormer-{variant.upper()} from: {ckpt}")

        self.model = SegformerForSemanticSegmentation.from_pretrained(
            ckpt,
            num_labels=num_labels,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
        )

        # ── Adapt first convolution for SAR channels ───────────────────────
        self._adapt_input_channels(in_channels, pretrained_channels)

        # ── Load local fine-tuned weights if provided ──────────────────────
        if local_weights is not None:
            self.load_checkpoint(local_weights)

    def _adapt_input_channels(
        self,
        in_channels: int,
        pretrained_channels: int,
    ) -> None:
        """
        Replace the first conv layer to accept `in_channels` input.

        Weight initialization strategy (from paper):
            - Average (mean pool) pretrained weights across channel dimension
            - Repeat to match new in_channels
            This preserves feature detector patterns while adapting for SAR.
        """
        # Access first patch embedding conv in MiT encoder
        # SegFormer: model.segformer.encoder.patch_embeddings[0].proj
        first_conv = self.model.segformer.encoder.patch_embeddings[0].proj

        # Original conv: (out_ch, pretrained_channels, kH, kW)
        old_weight = first_conv.weight.data.clone()  # (C_out, C_in_old, kH, kW)
        old_bias = first_conv.bias.data.clone() if first_conv.bias is not None else None

        out_channels = old_weight.shape[0]
        kH, kW = old_weight.shape[2], old_weight.shape[3]

        # Create new conv with in_channels
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(kH, kW),
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=(first_conv.bias is not None),
        )

        # Initialize new weights by averaging pretrained channel weights
        # old_weight: (out_ch, pretrained_channels, kH, kW)
        # Average across pretrained_channels dim → (out_ch, 1, kH, kW)
        mean_weight = old_weight.mean(dim=1, keepdim=True)  # (C_out, 1, kH, kW)

        # Repeat for in_channels and add small noise for diversity
        new_weight = mean_weight.repeat(1, in_channels, 1, 1)  # (C_out, 2, kH, kW)

        # Scale to preserve activation magnitudes
        new_weight = new_weight * (pretrained_channels / in_channels)

        new_conv.weight.data = new_weight
        if old_bias is not None and new_conv.bias is not None:
            new_conv.bias.data = old_bias

        # Replace in model
        self.model.segformer.encoder.patch_embeddings[0].proj = new_conv

        logger.info(
            f"Adapted first conv: {pretrained_channels}→{in_channels} channels "
            f"(init: mean of pretrained weights × {pretrained_channels}/{in_channels})"
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ):
        """
        Forward pass.

        Args:
            pixel_values: (B, C, H, W) — normalized SAR patches
            labels: (B, H, W) — integer mask (0=non-water, 1=water, 255=ignore)
            output_hidden_states: Return encoder hidden states for KD
            output_attentions: Return attention maps for KD

        Returns:
            HuggingFace SemanticSegmenterOutput with .logits (B, num_labels, H/4, W/4)
        """
        return self.model(
            pixel_values=pixel_values,
            labels=labels,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )

    def get_encoder_features(
        self,
        pixel_values: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Extract intermediate encoder features from all 4 MiT stages.
        Used for feature-level knowledge distillation.

        Returns:
            List of 4 feature tensors, shapes vary by stage:
                B0: [(B,32,H/4,W/4), (B,64,H/8,W/8), (B,160,H/16,W/16), (B,256,H/32,W/32)]
        """
        outputs = self.model.segformer(
            pixel_values=pixel_values,
            output_hidden_states=True,
        )
        # hidden_states: tuple of (B, C, H, W) feature maps, one per stage
        return list(outputs.hidden_states)

    def get_encoder_attentions(
        self,
        pixel_values: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Extract attention maps from all encoder stages.
        Used for attention transfer distillation.
        """
        outputs = self.model.segformer(
            pixel_values=pixel_values,
            output_attentions=True,
        )
        return list(outputs.attentions)

    def predict(
        self,
        pixel_values: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Predict binary water mask.

        Args:
            pixel_values: (B, C, H, W)
            target_size: (H, W) to upsample output to. Defaults to input size.

        Returns:
            (B, H, W) integer prediction (0=non-water, 1=water)
        """
        with torch.no_grad():
            outputs = self.forward(pixel_values)
            logits = outputs.logits  # (B, num_labels, H/4, W/4)

            if target_size is None:
                target_size = (pixel_values.shape[2], pixel_values.shape[3])

            # Upsample to target size (bilinear, as per paper)
            upsampled = F.interpolate(
                logits,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            return upsampled.argmax(dim=1)

    def load_checkpoint(self, path: str) -> None:
        """Load model weights from a local checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"Missing keys: {missing}")
        if unexpected:
            logger.warning(f"Unexpected keys: {unexpected}")
        logger.info(f"Loaded checkpoint: {path}")

    def save_checkpoint(self, path: str, extra: Optional[dict] = None) -> None:
        """Save model weights to a checkpoint file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_dict = {"model_state_dict": self.state_dict()}
        if extra:
            save_dict.update(extra)
        torch.save(save_dict, path)
        logger.info(f"Checkpoint saved: {path}")

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


import os


def build_model(
    variant: str = "b0",
    num_labels: int = 2,
    in_channels: int = 2,
    checkpoint: Optional[str] = None,
    local_weights: Optional[str] = None,
) -> SARSegFormer:
    """Factory function to build a SARSegFormer model."""
    model = SARSegFormer(
        variant=variant,
        num_labels=num_labels,
        in_channels=in_channels,
        checkpoint=checkpoint,
        local_weights=local_weights,
    )
    logger.info(
        f"Built SARSegFormer-{variant.upper()}: "
        f"{model.num_parameters / 1e6:.2f}M params "
        f"({model.num_trainable_parameters / 1e6:.2f}M trainable)"
    )
    return model
