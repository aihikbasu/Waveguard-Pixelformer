"""Novelty N9: Frequency-Manifold Consistency Regularizer (Anti-Drift Loss).

Solves G9 (the 2024-2026 "Authentic Anchor" / synthetic collapse problem):
Aligns coarse LL latent feature distributions between model-predicted reconstructions
and real image features using lightweight moment matching (mean + std) and cosine
similarity in frequency/latent space.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyManifoldLoss(nn.Module):
    """Aligns predicted and target LL latent statistics to prevent semantic drift."""

    def __init__(self, weight_mean: float = 1.0, weight_std: float = 1.0, weight_cos: float = 0.5):
        super().__init__()
        self.weight_mean = weight_mean
        self.weight_std = weight_std
        self.weight_cos = weight_cos

    def forward(self, z_pred: torch.Tensor, z_real: torch.Tensor) -> torch.Tensor:
        """Compute distribution alignment loss between two feature maps (B, C, H, W)."""
        if z_pred.shape != z_real.shape:
            raise ValueError(
                f"Shape mismatch in FrequencyManifoldLoss: {tuple(z_pred.shape)} vs {tuple(z_real.shape)}."
            )
        # Global spatial moment matching across each channel
        mu_p = z_pred.mean(dim=(0, 2, 3))
        mu_r = z_real.mean(dim=(0, 2, 3))
        std_p = z_pred.std(dim=(0, 2, 3), unbiased=False) + 1e-6
        std_r = z_real.std(dim=(0, 2, 3), unbiased=False) + 1e-6

        loss_mean = F.mse_loss(mu_p, mu_r)
        loss_std = F.mse_loss(std_p, std_r)

        # Sample-wise cosine consistency on spatially pooled embeddings
        vec_p = z_pred.mean(dim=(2, 3))
        vec_r = z_real.mean(dim=(2, 3))
        loss_cos = (1.0 - F.cosine_similarity(vec_p, vec_r, dim=-1)).mean()

        return self.weight_mean * loss_mean + self.weight_std * loss_std + self.weight_cos * loss_cos
