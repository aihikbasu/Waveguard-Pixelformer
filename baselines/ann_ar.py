"""Baseline 1: Autoregressive MLP (MADE-style ANN baseline).

Flattens a 2D image (C, H, W) into raster-scan pixel positions 0 .. H*W - 1
and enforces strict autoregressive masking so output logits at spatial pixel p
depend ONLY on input pixels strictly before p (0 .. p-1).

Purpose: Demonstrates why pure ANNs lack 2D spatial inductive bias and suffer
from poor parameter scaling compared to CNNs, PixelCNN, and WaveGuard.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedLinear(nn.Linear):
    """Linear layer with a fixed binary causal mask."""

    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.register_buffer("mask", mask.to(torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask, self.bias)


class AutoregressiveMLP(nn.Module):
    """MADE-style strictly causal Autoregressive MLP for image pixels."""

    def __init__(
        self,
        in_channels: int = 3,
        img_size: int = 32,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        num_bins: int = 256,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.img_size = img_size
        self.num_pixels = img_size * img_size
        self.num_bins = num_bins
        in_features = in_channels * self.num_pixels
        out_features = in_channels * self.num_pixels * num_bins

        if self.num_pixels < 2:
            raise ValueError("img_size must be >= 2 for autoregressive masking.")

        # Degrees indexed by spatial raster position p in [0, N-1]
        in_deg = torch.arange(self.num_pixels).repeat(in_channels)  # (C*N,)
        # Hidden degrees span [0, N-2] so every output p > 0 has valid predecessors
        hid_deg_base = torch.arange(hidden_dim) % (self.num_pixels - 1)
        # Output degrees: each (channel, pixel, bin) has degree = pixel position p
        out_deg = torch.arange(self.num_pixels).repeat_interleave(num_bins).repeat(in_channels)

        layers: list[nn.Module] = []
        # Input -> first hidden (hid >= in)
        m_in = (hid_deg_base[:, None] >= in_deg[None, :]).to(torch.float32)
        layers.append(MaskedLinear(in_features, hidden_dim, m_in))
        layers.append(nn.ReLU())

        # Hidden -> hidden (h2 >= h1)
        for _ in range(num_hidden_layers - 1):
            m_hid = (hid_deg_base[:, None] >= hid_deg_base[None, :]).to(torch.float32)
            layers.append(MaskedLinear(hidden_dim, hidden_dim, m_hid))
            layers.append(nn.ReLU())

        # Last hidden -> output (strictly out > hid => pixel p sees ONLY 0..p-1)
        m_out = (out_deg[:, None] > hid_deg_base[None, :]).to(torch.float32)
        layers.append(MaskedLinear(hidden_dim, out_features, m_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (B, num_bins, C, H, W)."""
        b, c, h, w = x.shape
        if c != self.in_channels or h != self.img_size or w != self.img_size:
            raise ValueError(
                f"Expected input (B, {self.in_channels}, {self.img_size}, {self.img_size}), "
                f"got {tuple(x.shape)}."
            )
        flat = x.reshape(b, -1)
        out = self.net(flat)  # (B, C * N * num_bins)
        out = out.view(b, c, h, w, self.num_bins).permute(0, 4, 1, 2, 3).contiguous()
        return out
