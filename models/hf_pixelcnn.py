"""Novelties N1 + N4 + N5: Orientation-Matched Gated HF-PixelCNN with Parallel Checkerboard.

Each high-frequency wavelet subband gets a convolution kernel aligned to its
directional energy:
  - 'LH' (horizontal edges): (1, 5) + (3, 3)
  - 'HL' (vertical edges):   (5, 1) + (3, 3)
  - 'HH' (diagonal texture): (3, 3) + dilated (3, 3)

In parallel checkerboard mode (use_n5=True), phase p sees ONLY global LL context
and pixels strictly from phases < p -> ZERO intra-phase leakage and O(num_phases)
parallel decoding waves!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.pixelcnn import MaskedConv2d
from .cfg_gate import CrossFrequencyGate
from .checkerboard import get_phase_mask, get_prior_context_mask
from .early_exit import EntropyEarlyExitGate


class _OrientationConv(nn.Module):
    """Lightweight orientation-matched gated block for a single HF subband."""

    def __init__(self, channels: int, orientation: str) -> None:
        super().__init__()
        orientation = orientation.upper()
        if orientation == "LH":
            k_orient, p_orient = (1, 5), (0, 2)
            self.branch1 = nn.Conv2d(channels, channels * 2, kernel_size=k_orient, padding=p_orient)
            self.branch2 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1)
        elif orientation == "HL":
            k_orient, p_orient = (5, 1), (2, 0)
            self.branch1 = nn.Conv2d(channels, channels * 2, kernel_size=k_orient, padding=p_orient)
            self.branch2 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1)
        elif orientation == "HH":
            self.branch1 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1)
            self.branch2 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=2, dilation=2)
        else:
            raise ValueError(f"orientation must be 'LH', 'HL', or 'HH', got '{orientation}'.")
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.branch1(x) + self.branch2(x)
        f, g = h.chunk(2, dim=1)
        return x + self.out_proj(torch.tanh(f) * torch.sigmoid(g))


class SubbandHFPixelCNN(nn.Module):
    """Predicts exact categorical logits for a single high-frequency subband (LH, HL, or HH)."""

    def __init__(
        self,
        in_channels: int = 3,
        global_channels: int = 64,
        hidden_channels: int = 48,
        num_layers: int = 3,
        orientation: str = "LH",
        num_bins: int = 256,
        use_n4_cfg_gate: bool = True,
        use_n5_parallel: bool = True,
        num_phases: int = 2,
        use_n6_early_exit: bool = False,
        early_exit_threshold: float = 0.35,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_bins = num_bins
        self.orientation = orientation.upper()
        self.use_n4_cfg_gate = use_n4_cfg_gate
        self.use_n5_parallel = use_n5_parallel
        self.num_phases = num_phases
        self.use_n6_early_exit = use_n6_early_exit
        self.early_exit_gate = (
            EntropyEarlyExitGate(hidden_channels, threshold=early_exit_threshold)
            if use_n6_early_exit
            else None
        )
        self.last_exit_ratio: float = 0.0

        if use_n5_parallel:
            # In checkerboard mode, causality is strictly enforced by prior_context_mask
            self.in_conv = nn.Conv2d(in_channels + 1, hidden_channels, kernel_size=3, padding=1)
            self.blocks = nn.ModuleList(
                [_OrientationConv(hidden_channels, self.orientation) for _ in range(num_layers)]
            )
        else:
            # Standard raster-scan Mask A / Mask B PixelCNN fallback (for ablation rows!)
            self.in_conv = MaskedConv2d(
                in_channels, hidden_channels, kernel_size=5, padding=2, mask_type="A"
            )
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.ReLU(),
                        MaskedConv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, mask_type="B"),
                    )
                    for _ in range(num_layers)
                ]
            )

        if use_n4_cfg_gate:
            self.cfg_gate = CrossFrequencyGate(global_channels, hidden_channels)
        else:
            self.simple_ctx = nn.Conv2d(global_channels, hidden_channels, kernel_size=1)

        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels * num_bins, kernel_size=1),
        )

    def _fuse_global(self, z_global: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if self.use_n4_cfg_gate:
            return self.cfg_gate(z_global, feat)
        z_up = (
            F.interpolate(z_global, size=feat.shape[-2:], mode="nearest")
            if z_global.shape[-2:] != feat.shape[-2:]
            else z_global
        )
        return feat + self.simple_ctx(z_up)

    def _predict_from_masked(self, x_masked: torch.Tensor, z_global: torch.Tensor) -> torch.Tensor:
        feat = self.in_conv(x_masked)
        feat = self._fuse_global(z_global, feat)
        exit_ratios: list[float] = []
        for idx, blk in enumerate(self.blocks):
            if self.early_exit_gate is not None and idx == 1:
                _, cont_mask, ratio = self.early_exit_gate(feat)
                exit_ratios.append(ratio)
                out_blk = blk(feat) if self.use_n5_parallel else (feat + blk(feat))
                # Flat/low-entropy positions retain early representation; complex ones continue
                feat = cont_mask * out_blk + (1.0 - cont_mask) * feat
            else:
                feat = blk(feat) if self.use_n5_parallel else (feat + blk(feat))
        self.last_exit_ratio = sum(exit_ratios) / len(exit_ratios) if exit_ratios else 0.0
        return self.head(feat)

    def forward(self, subband_norm: torch.Tensor, z_global: torch.Tensor) -> torch.Tensor:
        """Return categorical logits (B, num_bins, C, H, W) for this HF subband."""
        b, c, h, w = subband_norm.shape
        device = subband_norm.device

        if not self.use_n5_parallel:
            out = self._predict_from_masked(subband_norm, z_global)
            return out.view(b, self.num_bins, c, h, w)

        # Parallel checkerboard waves: phase p ONLY sees pixels from phases < p
        out_full = torch.zeros(
            (b, c * self.num_bins, h, w), dtype=subband_norm.dtype, device=device
        )
        for phase in range(self.num_phases):
            target_mask = get_phase_mask(h, w, phase, self.num_phases, device=device)
            prior_mask = get_prior_context_mask(h, w, phase, self.num_phases, device=device)
            prior_channel = prior_mask.expand(b, 1, h, w)
            x_in = torch.cat([subband_norm * prior_mask, prior_channel], dim=1)
            wave_out = self._predict_from_masked(x_in, z_global)
            out_full = out_full + wave_out * target_mask

        return out_full.view(b, self.num_bins, c, h, w)
