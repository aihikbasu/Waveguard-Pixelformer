"""Novelty N1: Exact Lossless Reversible Integer Haar (S-Transform) 2D DWT & IDWT.

Unlike floating-point wavelets, integer lifting maps integers to integers with
ZERO rounding error across any number of decomposition levels:

Forward 1D S-transform on adjacent pair (a, b):
    d = b - a
    s = a + floor(d / 2)

Inverse 1D S-transform from (s, d):
    a = s - floor(d / 2)
    b = a + d

Applied separably along width (W) then height (H) to yield (LL, LH, HL, HH).
All internal arithmetic uses signed torch.int32 to prevent uint8 overflow/underflow.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


def _check_4d_even(x: torch.Tensor, divisor: int = 2) -> None:
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}.")
    _, _, h, w = x.shape
    if h % divisor != 0 or w % divisor != 0:
        raise ValueError(
            f"Spatial dims ({h}, {w}) must be divisible by {divisor}."
        )


def _forward_1d_lifting(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    d = b - a
    s = a + torch.div(d, 2, rounding_mode="floor")
    return s, d


def _inverse_1d_lifting(s: torch.Tensor, d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    a = s - torch.div(d, 2, rounding_mode="floor")
    b = a + d
    return a, b


def integer_dwt2d(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-level exact reversible integer 2D Haar DWT (S-transform).

    Args:
        x: Integer tensor (uint8, int16, int32, or int64) of shape (B, C, H, W)
           where H and W are even.

    Returns:
        Tuple (LL, LH, HL, HH) of torch.int32 tensors, each of shape (B, C, H//2, W//2).
    """
    if x.is_floating_point() or x.is_complex():
        raise TypeError(
            f"integer_dwt2d requires an integer tensor for exact lossless lifting, got {x.dtype}."
        )
    _check_4d_even(x, divisor=2)
    x_i32 = x.to(torch.int32)

    # Step 1: Horizontal (along width W)
    w_even = x_i32[..., :, 0::2]
    w_odd = x_i32[..., :, 1::2]
    s_w, d_w = _forward_1d_lifting(w_even, w_odd)  # each: (B, C, H, W//2)

    # Step 2: Vertical (along height H) on both low-pass and high-pass columns
    ll, lh = _forward_1d_lifting(s_w[..., 0::2, :], s_w[..., 1::2, :])
    hl, hh = _forward_1d_lifting(d_w[..., 0::2, :], d_w[..., 1::2, :])
    return ll, lh, hl, hh


def integer_idwt2d(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Single-level exact reversible integer 2D Haar IDWT (S-transform inverse).

    Args:
        ll, lh, hl, hh: Integer subband tensors of identical shape (B, C, H//2, W//2).
        output_dtype: Optional target integer dtype (e.g. torch.uint8). If None, returns int32.

    Returns:
        Reconstructed integer tensor of shape (B, C, H, W).
    """
    for name, t in (("ll", ll), ("lh", lh), ("hl", hl), ("hh", hh)):
        if t.is_floating_point() or t.is_complex():
            raise TypeError(f"Subband '{name}' must be an integer tensor, got {t.dtype}.")
        if t.ndim != 4:
            raise ValueError(f"Subband '{name}' must be 4D (B, C, H, W), got {tuple(t.shape)}.")
    if not (ll.shape == lh.shape == hl.shape == hh.shape):
        raise ValueError(
            f"All subbands must have identical shapes, got "
            f"{tuple(ll.shape)}, {tuple(lh.shape)}, {tuple(hl.shape)}, {tuple(hh.shape)}."
        )

    ll_i = ll.to(torch.int32)
    lh_i = lh.to(torch.int32)
    hl_i = hl.to(torch.int32)
    hh_i = hh.to(torch.int32)

    b, c, h_half, w_half = ll_i.shape

    # Step 1: Inverse vertical (along height H)
    s_even, s_odd = _inverse_1d_lifting(ll_i, lh_i)
    d_even, d_odd = _inverse_1d_lifting(hl_i, hh_i)

    s_w = torch.empty((b, c, h_half * 2, w_half), dtype=torch.int32, device=ll_i.device)
    s_w[..., 0::2, :] = s_even
    s_w[..., 1::2, :] = s_odd

    d_w = torch.empty((b, c, h_half * 2, w_half), dtype=torch.int32, device=ll_i.device)
    d_w[..., 0::2, :] = d_even
    d_w[..., 1::2, :] = d_odd

    # Step 2: Inverse horizontal (along width W)
    w_even, w_odd = _inverse_1d_lifting(s_w, d_w)

    x_rec = torch.empty((b, c, h_half * 2, w_half * 2), dtype=torch.int32, device=ll_i.device)
    x_rec[..., :, 0::2] = w_even
    x_rec[..., :, 1::2] = w_odd

    if output_dtype is not None:
        return x_rec.to(output_dtype)
    return x_rec


def multilevel_integer_dwt2d(
    x: torch.Tensor, levels: int = 2
) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Multi-level exact lossless 2D Haar DWT (recursively decomposes LL).

    Args:
        x: Integer tensor (B, C, H, W) with H, W divisible by 2**levels.
        levels: Number of decomposition levels (>= 1).

    Returns:
        (ll_final, high_freq_list) where high_freq_list is ordered from
        finest level (index 0: H/2 x W/2) to coarsest level (index -1: H/2^L x W/2^L).
    """
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}.")
    _check_4d_even(x, divisor=2 ** levels)

    ll = x.to(torch.int32)
    high_freqs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _ in range(levels):
        ll, lh, hl, hh = integer_dwt2d(ll)
        high_freqs.append((lh, hl, hh))
    return ll, high_freqs


def multilevel_integer_idwt2d(
    ll_final: torch.Tensor,
    high_freqs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact inverse of `multilevel_integer_dwt2d`."""
    ll = ll_final.to(torch.int32)
    for lh, hl, hh in reversed(high_freqs):
        ll = integer_idwt2d(ll, lh, hl, hh)
    if output_dtype is not None:
        return ll.to(output_dtype)
    return ll


class IntegerHaarDWT2D(nn.Module):
    """nn.Module wrapper around the exact lossless integer Haar DWT/IDWT (N1)."""

    def __init__(self, levels: int = 2) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}.")
        self.levels = levels

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        return multilevel_integer_dwt2d(x, levels=self.levels)

    def inverse(
        self,
        ll_final: torch.Tensor,
        high_freqs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        output_dtype: torch.dtype | None = torch.uint8,
    ) -> torch.Tensor:
        return multilevel_integer_idwt2d(ll_final, high_freqs, output_dtype=output_dtype)
