"""Baseline 3: Classic PixelCNN (Mask A / Mask B convolutions).

NOTE: BatchNorm is deliberately omitted because spatial batch statistics leak
information from future pixels into earlier positions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedConv2d(nn.Conv2d):
    """2D causal convolution with Mask A (excludes center) or Mask B (includes center)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        mask_type: str = "B",
        **kwargs,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, **kwargs)
        mask_type = mask_type.upper()
        if mask_type not in ("A", "B"):
            raise ValueError(f"mask_type must be 'A' or 'B', got '{mask_type}'.")

        _, _, kh, kw = self.weight.shape
        cy, cx = kh // 2, kw // 2

        mask = torch.ones_like(self.weight, dtype=torch.float32)
        if cy + 1 < kh:
            mask[:, :, cy + 1 :, :] = 0.0
        if cx + 1 < kw:
            mask[:, :, cy, cx + 1 :] = 0.0
        if mask_type == "A":
            mask[:, :, cy, cx] = 0.0

        self.register_buffer("mask", mask)
        self.mask_type = mask_type

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            x,
            self.weight * self.mask,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class _MaskedResBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.ReLU(),
            MaskedConv2d(channels, channels // 2, kernel_size=1, mask_type="B"),
            nn.ReLU(),
            MaskedConv2d(channels // 2, channels // 2, kernel_size=kernel_size, padding=pad, mask_type="B"),
            nn.ReLU(),
            MaskedConv2d(channels // 2, channels, kernel_size=1, mask_type="B"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PixelCNN(nn.Module):
    """Classic PixelCNN producing categorical logits (B, num_bins, C, H, W)."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        num_layers: int = 5,
        kernel_size: int = 7,
        num_bins: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_bins = num_bins
        pad = kernel_size // 2

        self.input_conv = MaskedConv2d(
            in_channels, hidden_channels, kernel_size=kernel_size, padding=pad, mask_type="A"
        )
        self.res_blocks = nn.Sequential(
            *[_MaskedResBlock(hidden_channels, kernel_size=3) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.ReLU(),
            MaskedConv2d(hidden_channels, hidden_channels, kernel_size=1, mask_type="B"),
            nn.ReLU(),
            MaskedConv2d(hidden_channels, in_channels * num_bins, kernel_size=1, mask_type="B"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        out = self.input_conv(x)
        out = self.res_blocks(out)
        out = self.head(out)
        return out.view(b, self.num_bins, c, h, w)
