"""Novelty N5: Checkerboard-Wavelet Parallel Block Partitioning & Wave Counting.

Partitions a 2D wavelet subband of shape (H, W) into disjoint phase groups:
  - num_phases=2: classic even/odd checkerboard  ((y + x) % 2)
  - num_phases=4: 2x2 sublattice partitioning   ((y % 2) * 2 + (x % 2))

Every pixel in phase p depends ONLY on the coarse LL context and pixels in
phases < p. This cuts sequential decoding from O(H*W) steps to O(num_phases)
parallel waves per wavelet scale.
"""

from __future__ import annotations

import torch


def get_phase_map(h: int, w: int, num_phases: int = 2, device: torch.device | None = None) -> torch.Tensor:
    """Return int64 tensor of shape (1, 1, H, W) assigning each pixel to phase in [0, num_phases-1]."""
    if num_phases not in (2, 4):
        raise ValueError(f"num_phases must be 2 or 4, got {num_phases}.")
    yy = torch.arange(h, device=device).view(h, 1).expand(h, w)
    xx = torch.arange(w, device=device).view(1, w).expand(h, w)
    if num_phases == 2:
        phase_map = (yy + xx) % 2
    else:
        phase_map = (yy % 2) * 2 + (xx % 2)
    return phase_map.view(1, 1, h, w)


def get_phase_mask(
    h: int, w: int, phase: int, num_phases: int = 2, device: torch.device | None = None
) -> torch.Tensor:
    """Return float32 mask (1, 1, H, W) == 1.0 strictly at pixels belonging to `phase`."""
    if not (0 <= phase < num_phases):
        raise ValueError(f"phase must be in [0, {num_phases - 1}], got {phase}.")
    return (get_phase_map(h, w, num_phases, device=device) == phase).to(torch.float32)


def get_prior_context_mask(
    h: int, w: int, phase: int, num_phases: int = 2, device: torch.device | None = None
) -> torch.Tensor:
    """Return float32 mask (1, 1, H, W) == 1.0 strictly at pixels from earlier phases (< phase)."""
    if not (0 <= phase < num_phases):
        raise ValueError(f"phase must be in [0, {num_phases - 1}], got {phase}.")
    return (get_phase_map(h, w, num_phases, device=device) < phase).to(torch.float32)
