"""Novelty N2: Content-Adaptive Hilbert / Diagonal Salience Scan Order Router.

Replaces rigid top-left-to-bottom-right raster ordering with a tiny ANN/CNN
edge-salience router operating on the coarse LL subband. Selects among K=4
structure-preserving 2D scan orders:
  0: Hilbert space-filling curve
  1: Reverse Hilbert curve
  2: Top-left -> bottom-right diagonal sweep
  3: Top-right -> bottom-left diagonal sweep

Uses straight-through Gumbel-Softmax during training and hard argmax at eval time.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hilbert_curve_indices(size: int) -> List[int]:
    """Generate row-major flat indices following a 2D Hilbert curve for power-of-2 size."""
    if size <= 0 or (size & (size - 1)) != 0:
        # Fallback for non-power-of-2 grids: snake/boustrophedon row scan
        idx: List[int] = []
        for y in range(size):
            xs = range(size) if y % 2 == 0 else range(size - 1, -1, -1)
            idx.extend(y * size + x for x in xs)
        return idx

    def _d2xy(n: int, d: int) -> tuple[int, int]:
        x = y = 0
        t = d
        s = 1
        while s < n:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            if ry == 0:
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            x += s * rx
            y += s * ry
            t //= 4
            s *= 2
        return x, y

    indices = []
    for d in range(size * size):
        x, y = _d2xy(size, d)
        indices.append(y * size + x)
    return indices


def _diagonal_sweep_indices(h: int, w: int, reverse_x: bool = False) -> List[int]:
    """Generate diagonal anti-diagonal sweep indices over an (h, w) grid."""
    indices: List[int] = []
    for s in range(h + w - 1):
        for y in range(h):
            x = s - y
            if 0 <= x < w:
                col = (w - 1 - x) if reverse_x else x
                indices.append(y * w + col)
    return indices


def build_scan_order_bank(h: int, w: int, device: torch.device | None = None) -> torch.Tensor:
    """Build tensor of shape (4, H*W) containing 4 structure-preserving permutations."""
    if h == w:
        hilbert = _hilbert_curve_indices(h)
    else:
        # Rectangular fallback: boustrophedon snake order
        hilbert = [
            y * w + (x if y % 2 == 0 else w - 1 - x)
            for y in range(h)
            for x in range(w)
        ]
    rev_hilbert = list(reversed(hilbert))
    diag_tl = _diagonal_sweep_indices(h, w, reverse_x=False)
    diag_tr = _diagonal_sweep_indices(h, w, reverse_x=True)
    return torch.tensor([hilbert, rev_hilbert, diag_tl, diag_tr], dtype=torch.int64, device=device)


class SalienceScanRouter(nn.Module):
    """Lightweight Sobel edge-salience + ANN router picking a 2D scan order."""

    def __init__(self, in_channels: int = 3, hidden_dim: int = 32, num_orders: int = 4) -> None:
        super().__init__()
        self.num_orders = num_orders

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        # Features per image: [gx_mean, gy_mean, mag_mean, mag_std, intensity_std]
        self.router_mlp = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_orders),
        )

    def _extract_salience_features(self, ll_norm: torch.Tensor) -> torch.Tensor:
        gray = ll_norm.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        gx = F.conv2d(gray, self.sobel_x, padding=1).abs()
        gy = F.conv2d(gray, self.sobel_y, padding=1).abs()
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        feats = torch.cat(
            [
                gx.mean(dim=(2, 3)),
                gy.mean(dim=(2, 3)),
                mag.mean(dim=(2, 3)),
                mag.std(dim=(2, 3)),
                gray.std(dim=(2, 3)),
            ],
            dim=1,
        )  # (B, 5)
        return feats

    def forward(
        self, ll_norm: torch.Tensor, temperature: float = 1.0
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        """Select optimal scan order for the batch.

        Returns:
            weights:      (B, K) soft/hard routing weights (straight-through Gumbel-Softmax).
            order_idx:    int index in [0, K-1] of dominant selected scan order.
            order_perm:   (H*W,) int64 permutation tensor for that scan order.
        """
        _, _, h, w = ll_norm.shape
        feats = self._extract_salience_features(ll_norm)
        logits = self.router_mlp(feats)  # (B, K)

        if self.training:
            weights = F.gumbel_softmax(logits, tau=temperature, hard=True, dim=-1)
        else:
            idx = logits.argmax(dim=-1)
            weights = F.one_hot(idx, num_classes=self.num_orders).to(logits.dtype)

        order_idx = int(weights.mean(dim=0).argmax().item())
        bank = build_scan_order_bank(h, w, device=ll_norm.device)
        order_perm = bank[order_idx]
        return weights, order_idx, order_perm
