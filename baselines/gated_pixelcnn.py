"""Baseline 4: Blind-Spot-Free Gated PixelCNN (Vertical + Horizontal stacks).

Eliminates the classic upper-right PixelCNN blind spot by separating:
  - Vertical stack: sees all rows strictly above (shifted down by 1 row before merging).
  - Horizontal stack: sees pixels strictly left on the current row (Mask A at layer 0).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pixelcnn import MaskedConv2d


def _shift_down(x: torch.Tensor) -> torch.Tensor:
    """Shift feature map down by 1 row, filling the top row with zeros."""
    return F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]


class _VerticalConv2d(nn.Conv2d):
    """Convolves over rows <= current row with symmetric horizontal context."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        pad_w = kernel_size // 2
        self.pad_h = kernel_size - 1
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            padding=(0, pad_w),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (0, 0, self.pad_h, 0))
        return super().forward(x_pad)


class GatedCausalBlock(nn.Module):
    """Single Gated PixelCNN layer combining vertical and horizontal causal stacks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        mask_type: str = "B",
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.mask_type = mask_type.upper()
        self.residual = residual and (in_channels == out_channels)

        self.v_conv = _VerticalConv2d(in_channels, 2 * out_channels, kernel_size=kernel_size)
        self.v_to_h = nn.Conv2d(2 * out_channels, 2 * out_channels, kernel_size=1)
        self.h_conv = MaskedConv2d(
            in_channels,
            2 * out_channels,
            kernel_size=(1, kernel_size),
            padding=(0, kernel_size // 2),
            mask_type=self.mask_type,
        )
        self.h_out = nn.Conv2d(out_channels, out_channels, kernel_size=1)

    @staticmethod
    def _gate(x: torch.Tensor) -> torch.Tensor:
        f, g = x.chunk(2, dim=1)
        return torch.tanh(f) * torch.sigmoid(g)

    def forward(self, v_in: torch.Tensor, h_in: torch.Tensor):
        v_raw = self.v_conv(v_in)
        v_out = self._gate(v_raw)

        # Shift vertical output down by 1 row so position (i, j) only sees rows < i
        v_shifted = _shift_down(v_raw)
        h_raw = self.h_conv(h_in) + self.v_to_h(v_shifted)
        h_gated = self._gate(h_raw)
        h_out = self.h_out(h_gated)

        if self.residual:
            h_out = h_in + h_out
        return v_out, h_out


class GatedPixelCNN(nn.Module):
    """Blind-spot-free Gated PixelCNN outputting (B, num_bins, C, H, W) logits."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 64,
        num_layers: int = 5,
        kernel_size: int = 5,
        num_bins: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_bins = num_bins

        self.input_layer = GatedCausalBlock(
            in_channels, hidden_channels, kernel_size=kernel_size, mask_type="A", residual=False
        )
        self.layers = nn.ModuleList(
            [
                GatedCausalBlock(
                    hidden_channels, hidden_channels, kernel_size=3, mask_type="B", residual=True
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels * num_bins, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        v, h_feat = self.input_layer(x, x)
        for layer in self.layers:
            v, h_feat = layer(v, h_feat)
        out = self.head(h_feat)
        return out.view(b, self.num_bins, c, h, w)
