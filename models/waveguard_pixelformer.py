"""WaveGuard-PixelFormer (Core Tier: N1, N2, N4, N5, N8).

Assembles the toggleable Core Tier architecture:
  - N1: Lossless Integer Haar 2D DWT + Causal LL Transformer + Orientation-Matched HF PixelCNNs
  - N2: Content-Adaptive Hilbert / Diagonal Salience Scan Order Router
  - N4: Cross-Frequency Gated Fusion (CFG-Gate)
  - N5: Checkerboard-Wavelet Parallel Block Decoding (2 or 4 waves instead of H*W steps)
  - (N8 lives in `losses/dual_loss.py`: DualWaveGuardLoss)

Every novelty flag defaults to True and can be toggled False for clean ablation rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from .hf_pixelcnn import SubbandHFPixelCNN
from .ll_transformer import LLSubbandTransformer
from .salience_router import SalienceScanRouter
from .wavelet import IntegerHaarDWT2D


def _ll_to_norm_and_target(ll_int: torch.Tensor, num_bins: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map integer LL subband into float [-1, 1] and clamped integer bins [0, num_bins-1]."""
    if num_bins == 256:
        tgt = ll_int.clamp(0, 255).to(torch.int64)
        norm = tgt.to(torch.float32) / 127.5 - 1.0
        return norm, tgt
    # General bin mapping when running lightweight test configs (e.g. num_bins=16)
    tgt = torch.div(ll_int.clamp(0, 255) * num_bins, 256, rounding_mode="floor").clamp(0, num_bins - 1).to(torch.int64)
    norm = tgt.to(torch.float32) / max((num_bins - 1) / 2.0, 1.0) - 1.0
    return norm, tgt


def _hf_to_norm_and_target(hf_int: torch.Tensor, num_bins: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map signed integer HF subband (~[-255, 255]) into float [-1, 1] and bins [0, num_bins-1]."""
    # Center 0 at midpoint and clip extremes cleanly into [0, 511] before binning
    shifted = (hf_int + 256).clamp(0, 511)
    if num_bins == 256:
        tgt = torch.div(shifted, 2, rounding_mode="floor").clamp(0, 255).to(torch.int64)
    else:
        tgt = torch.div(shifted * num_bins, 512, rounding_mode="floor").clamp(0, num_bins - 1).to(torch.int64)
    norm = hf_int.clamp(-255, 255).to(torch.float32) / 255.0
    return norm, tgt


@dataclass
class WaveGuardOutput:
    ll_logits: torch.Tensor
    ll_target: torch.Tensor
    hf_logits: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    hf_targets: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    z_global: torch.Tensor
    scan_order_idx: int | None
    routing_weights: torch.Tensor | None
    parallel_waves_per_subband: int


class WaveGuardPixelFormer(nn.Module):
    """Modular Core-Tier WaveGuard-PixelFormer supporting flags for N1, N2, N4, N5."""

    def __init__(
        self,
        in_channels: int = 3,
        levels: int = 2,
        d_model: int = 64,
        num_tf_layers: int = 3,
        num_heads: int = 4,
        hf_hidden_channels: int = 48,
        num_hf_layers: int = 3,
        num_bins: int = 256,
        use_n2_adaptive_scan: bool = True,
        use_n4_cfg_gate: bool = True,
        use_n5_parallel: bool = True,
        num_phases: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.levels = levels
        self.num_bins = num_bins
        self.use_n2_adaptive_scan = use_n2_adaptive_scan
        self.use_n4_cfg_gate = use_n4_cfg_gate
        self.use_n5_parallel = use_n5_parallel
        self.num_phases = num_phases

        self.dwt = IntegerHaarDWT2D(levels=levels)
        self.ll_transformer = LLSubbandTransformer(
            in_channels=in_channels,
            d_model=d_model,
            num_layers=num_tf_layers,
            num_heads=num_heads,
            num_bins=num_bins,
        )
        self.scan_router = SalienceScanRouter(in_channels=in_channels) if use_n2_adaptive_scan else None

        # Per-level orientation-matched HF PixelCNN modules (LH, HL, HH)
        self.hf_models = nn.ModuleList()
        for _ in range(levels):
            level_dict = nn.ModuleDict(
                {
                    orient: SubbandHFPixelCNN(
                        in_channels=in_channels,
                        global_channels=d_model,
                        hidden_channels=hf_hidden_channels,
                        num_layers=num_hf_layers,
                        orientation=orient,
                        num_bins=num_bins,
                        use_n4_cfg_gate=use_n4_cfg_gate,
                        use_n5_parallel=use_n5_parallel,
                        num_phases=num_phases,
                    )
                    for orient in ("LH", "HL", "HH")
                }
            )
            self.hf_models.append(level_dict)

    def forward(self, x_uint8: torch.Tensor, temperature: float = 1.0) -> WaveGuardOutput:
        """Run full multi-scale wavelet decomposition + causal prediction.

        Args:
            x_uint8: Integer image tensor of shape (B, C, H, W) in [0, 255].
                     H and W must be divisible by 2**levels.
        """
        ll_int, high_freqs_int = self.dwt(x_uint8)
        ll_norm, ll_target = _ll_to_norm_and_target(ll_int, num_bins=self.num_bins)

        scan_order_idx: int | None = None
        routing_weights: torch.Tensor | None = None
        scan_perm: torch.Tensor | None = None
        if self.scan_router is not None:
            routing_weights, scan_order_idx, scan_perm = self.scan_router(
                ll_norm, temperature=temperature
            )

        ll_logits, z_global = self.ll_transformer(ll_norm, scan_order=scan_perm)

        hf_logits_list: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        hf_targets_list: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for lvl_idx, (lh_i, hl_i, hh_i) in enumerate(high_freqs_int):
            lh_n, lh_t = _hf_to_norm_and_target(lh_i, num_bins=self.num_bins)
            hl_n, hl_t = _hf_to_norm_and_target(hl_i, num_bins=self.num_bins)
            hh_n, hh_t = _hf_to_norm_and_target(hh_i, num_bins=self.num_bins)

            lvl_net: Dict[str, SubbandHFPixelCNN] = self.hf_models[lvl_idx]  # type: ignore[assignment]
            lh_l = lvl_net["LH"](lh_n, z_global)
            hl_l = lvl_net["HL"](hl_n, z_global)
            hh_l = lvl_net["HH"](hh_n, z_global)

            hf_logits_list.append((lh_l, hl_l, hh_l))
            hf_targets_list.append((lh_t, hl_t, hh_t))

        waves = self.num_phases if self.use_n5_parallel else (x_uint8.shape[-2] * x_uint8.shape[-1]) // 4
        return WaveGuardOutput(
            ll_logits=ll_logits,
            ll_target=ll_target,
            hf_logits=hf_logits_list,
            hf_targets=hf_targets_list,
            z_global=z_global,
            scan_order_idx=scan_order_idx,
            routing_weights=routing_weights,
            parallel_waves_per_subband=waves,
        )
