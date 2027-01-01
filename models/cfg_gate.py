"""Novelty N4: Cross-Frequency Gated Fusion (CFG-Gate, SwiGLU-inspired).

Dynamically balances upsampled global Transformer context `Z_global` against
local high-frequency PixelCNN residuals `F_hf`:

    G     = sigmoid(W_g [Z_global_up, F_hf])
    F'_hf = G * tanh(W_v F_hf) + (1 - G) * (W_c Z_global_up)

Prevents feature-scale mismatch and reduces overfitting on small datasets.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossFrequencyGate(nn.Module):
    """Fuses global LL Transformer context with local high-frequency features."""

    def __init__(self, global_channels: int, hf_channels: int) -> None:
        super().__init__()
        self.z_proj = nn.Conv2d(global_channels, hf_channels, kernel_size=1)
        self.gate_proj = nn.Conv2d(hf_channels * 2, hf_channels, kernel_size=1)
        self.hf_proj = nn.Conv2d(hf_channels, hf_channels, kernel_size=1)
        self.ctx_proj = nn.Conv2d(hf_channels, hf_channels, kernel_size=1)

    def forward(self, z_global: torch.Tensor, f_hf: torch.Tensor) -> torch.Tensor:
        """Fuse `z_global` (B, C_g, h_g, w_g) into `f_hf` (B, C_h, H_s, W_s)."""
        if z_global.shape[-2:] != f_hf.shape[-2:]:
            z_up = F.interpolate(z_global, size=f_hf.shape[-2:], mode="nearest")
        else:
            z_up = z_global
        z_up = self.z_proj(z_up)

        gate = torch.sigmoid(self.gate_proj(torch.cat([z_up, f_hf], dim=1)))
        fused = gate * torch.tanh(self.hf_proj(f_hf)) + (1.0 - gate) * self.ctx_proj(z_up)
        return f_hf + fused
