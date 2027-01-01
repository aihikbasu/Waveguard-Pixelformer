"""Novelty N3: Bidirectional Border-Anchored Multi-Stream Context (BBMC).

Encodes STRICTLY observed pixels (`mask_obs == 1`) using partial/masked convolutions
renormalized by the number of valid observed pixels inside each receptive window.
Target/missing pixels (`mask_obs == 0`) are multiplied out BEFORE every convolution
so target information can NEVER leak into the border-anchor representation.

Solves G1: raster-scan PixelCNN failing on top-half or arbitrary-mask inpainting.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialConv2d(nn.Module):
    """2D partial convolution operating strictly on valid observed pixels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        self.register_buffer("mask_kernel", torch.ones(1, 1, kernel_size, kernel_size))
        self.window_area = float(kernel_size * kernel_size)
        self.padding = padding

    def forward(self, x: torch.Tensor, mask_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply partial convolution.

        Args:
            x: Feature tensor (B, C_in, H, W).
            mask_obs: Binary observed mask (B, 1, H, W), 1 = known/observed, 0 = missing/target.
        """
        # Zero out missing pixels strictly before convolution
        x_masked = x * mask_obs
        out = self.conv(x_masked)

        with torch.no_grad():
            valid_counts = F.conv2d(mask_obs, self.mask_kernel, padding=self.padding)
            new_mask = (valid_counts > 0).to(x.dtype)
            scale = torch.where(
                valid_counts > 0,
                self.window_area / valid_counts.clamp(min=1.0),
                torch.zeros_like(valid_counts),
            )

        out = (out * scale + self.bias) * new_mask
        return out, new_mask


class BorderAnchoredEncoder(nn.Module):
    """Lightweight bidirectional border encoder producing global+spatial anchors from known pixels."""

    def __init__(self, in_channels: int = 3, out_channels: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.in_conv = PartialConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.layers = nn.ModuleList(
            [PartialConv2d(out_channels, out_channels, kernel_size=3, padding=1) for _ in range(num_layers)]
        )
        self.proj = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    def forward(self, x_norm: torch.Tensor, mask_obs: torch.Tensor) -> torch.Tensor:
        """Encode strictly observed pixels into a border-anchor map (B, out_channels, H, W).

        GUARANTEE: Replacing any pixel where `mask_obs == 0` with arbitrary noise
        produces an IDENTICAL output tensor.
        """
        if mask_obs.shape[1] != 1:
            raise ValueError(f"mask_obs must have 1 channel (B, 1, H, W), got {tuple(mask_obs.shape)}.")
        mask = (mask_obs > 0.5).to(x_norm.dtype)
        # Hard-zero target pixels at input boundary too
        h, m = self.in_conv(x_norm * mask, mask)
        h = F.gelu(h)
        for layer in self.layers:
            h, m = layer(h, m)
            h = F.gelu(h)
        return self.proj(h)
