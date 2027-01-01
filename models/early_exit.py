"""Novelty N6: Dynamic Entropy-Guided Early-Exit Gate (Adaptive Depth Routing).

Attached to intermediate feature maps inside high-frequency subband decoders.
Estimates per-pixel predictive entropy/complexity score in [0, 1]. Flat/low-entropy
background pixels below threshold `tau` bypass deeper layers at inference time,
saving FLOPs and latency while reserving full depth for complex edges/textures.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EntropyEarlyExitGate(nn.Module):
    """Lightweight ANN/1x1-conv gate deciding which spatial positions exit early."""

    def __init__(self, channels: int, threshold: float = 0.35) -> None:
        super().__init__()
        self.threshold = threshold
        self.scorer = nn.Sequential(
            nn.Conv2d(channels, max(channels // 2, 8), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(channels // 2, 8), 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(
        self, feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Compute complexity scores and early-exit mask.

        Returns:
            complexity: (B, 1, H, W) in [0, 1] (low => flat/easy => early exit).
            continue_mask: (B, 1, H, W) float mask (1 = run deep layers, 0 = exit early).
            exit_ratio: Fraction of spatial positions exiting early (0.0 .. 1.0).
        """
        complexity = self.scorer(feat)
        continue_mask = (complexity >= self.threshold).to(feat.dtype)
        exit_ratio = float((1.0 - continue_mask).mean().item())
        return complexity, continue_mask, exit_ratio
