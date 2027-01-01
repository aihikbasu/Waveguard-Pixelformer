"""Exact discrete likelihood losses converting cleanly to Bits Per Dimension (BPD).

For lossless image compression and density estimation:
    BPD = NLL_per_dimension_in_nats / ln(2)

Supports standard 256-way categorical cross-entropy on uint8 pixels (0..255).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LN2 = math.log(2.0)


def nats_to_bpd(nll_nats: torch.Tensor | float) -> torch.Tensor | float:
    """Convert negative log-likelihood in nats/dim to bits/dim (BPD)."""
    return nll_nats / LN2


def categorical_nll_loss(
    logits: torch.Tensor,
    targets_uint8: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute exact 256-way categorical NLL (in nats per dimension).

    Args:
        logits: Model logits of shape (B, num_bins, C, H, W).
        targets_uint8: Integer pixel targets of shape (B, C, H, W) in [0, num_bins - 1].
        reduction: 'mean', 'sum', or 'none'.

    Returns:
        Scalar loss tensor (for 'mean'/'sum') or (B, C, H, W) tensor (for 'none').
    """
    if logits.ndim != 5:
        raise ValueError(f"Expected logits (B, num_bins, C, H, W), got {tuple(logits.shape)}.")
    if targets_uint8.ndim != 4:
        raise ValueError(f"Expected targets (B, C, H, W), got {tuple(targets_uint8.shape)}.")
    targets = targets_uint8.to(torch.int64)
    return F.cross_entropy(logits, targets, reduction=reduction)


def compute_bpd(logits: torch.Tensor, targets_uint8: torch.Tensor) -> torch.Tensor:
    """Compute exact Bits Per Dimension (BPD) from categorical logits."""
    return nats_to_bpd(categorical_nll_loss(logits, targets_uint8, reduction="mean"))
