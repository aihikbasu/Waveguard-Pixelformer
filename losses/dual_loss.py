"""Novelty N8: Dual-Objective Exact NLL + Uncertainty-Weighted Edge-SSIM Loss.

Combines:
  1. Exact categorical NLL across LL and all high-frequency wavelet subbands (BPD).
  2. A cosine-annealed, homoscedastic-uncertainty-weighted Sobel Edge + SSIM proxy
     applied STRICTLY to the soft-expected coarse LL reconstruction so high-frequency
     likelihoods remain calibrated for exact lossless compression.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dmll import categorical_nll_loss, nats_to_bpd


def _ssim_loss(x: torch.Tensor, y: torch.Tensor, window_size: int = 3) -> torch.Tensor:
    """Lightweight differentiable 1 - SSIM loss in [0, 2] for small LL subbands."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2

    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = (F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y2).clamp(min=0.0)
    sig_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_xy

    ssim_map = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return (1.0 - ssim_map).mean()


class DualWaveGuardLoss(nn.Module):
    """Exact multi-subband NLL + optional cosine-annealed Edge-SSIM on LL (N8)."""

    def __init__(self, use_n8_dual_loss: bool = True, max_edge_weight: float = 0.2) -> None:
        super().__init__()
        self.use_n8_dual_loss = use_n8_dual_loss
        self.max_edge_weight = max_edge_weight

        # Learnable homoscedastic log-variances for uncertainty weighting
        self.log_var_nll = nn.Parameter(torch.zeros(1))
        self.log_var_edge = nn.Parameter(torch.zeros(1))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _edge_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        g_pred = pred.mean(dim=1, keepdim=True)
        g_tgt = target.mean(dim=1, keepdim=True)
        px = F.conv2d(g_pred, self.sobel_x, padding=1)
        py = F.conv2d(g_pred, self.sobel_y, padding=1)
        tx = F.conv2d(g_tgt, self.sobel_x, padding=1)
        ty = F.conv2d(g_tgt, self.sobel_y, padding=1)
        return F.l1_loss(px, tx) + F.l1_loss(py, ty)

    def forward(
        self,
        ll_logits: torch.Tensor,
        ll_targets: torch.Tensor,
        hf_logits_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        hf_targets_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        epoch_progress: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and exact BPD metrics.

        Args:
            epoch_progress: Float in [0.0, 1.0] driving cosine annealing of Edge-SSIM weight.
        """
        total_nll_sum = categorical_nll_loss(ll_logits, ll_targets, reduction="sum")
        total_dims = ll_targets.numel()

        for (lh_l, hl_l, hh_l), (lh_t, hl_t, hh_t) in zip(hf_logits_list, hf_targets_list):
            total_nll_sum = total_nll_sum + categorical_nll_loss(lh_l, lh_t, reduction="sum")
            total_nll_sum = total_nll_sum + categorical_nll_loss(hl_l, hl_t, reduction="sum")
            total_nll_sum = total_nll_sum + categorical_nll_loss(hh_l, hh_t, reduction="sum")
            total_dims += lh_t.numel() + hl_t.numel() + hh_t.numel()

        nll_mean = total_nll_sum / max(total_dims, 1)
        bpd = nats_to_bpd(nll_mean)

        if not self.use_n8_dual_loss:
            return {
                "loss": nll_mean,
                "nll": nll_mean.detach(),
                "bpd": bpd.detach(),
                "edge_ssim": torch.tensor(0.0, device=nll_mean.device),
            }

        # Soft-expected LL reconstruction in [0, 1] for differentiable Edge-SSIM
        num_bins = ll_logits.shape[1]
        probs = F.softmax(ll_logits, dim=1)
        bin_vals = torch.linspace(0.0, 1.0, num_bins, device=ll_logits.device).view(1, num_bins, 1, 1, 1)
        ll_hat = (probs * bin_vals).sum(dim=1)
        ll_tgt_f = ll_targets.to(ll_logits.dtype) / max(num_bins - 1, 1)

        edge_ssim = _ssim_loss(ll_hat, ll_tgt_f) + 0.5 * self._edge_loss(ll_hat, ll_tgt_f)

        # Cosine anneal Edge-SSIM weight down to 0 so final PMFs stay strictly calibrated
        progress = max(0.0, min(1.0, float(epoch_progress)))
        anneal = 0.5 * (1.0 + math.cos(math.pi * progress)) * self.max_edge_weight

        loss = (
            torch.exp(-self.log_var_nll) * nll_mean + self.log_var_nll
            + anneal * (torch.exp(-self.log_var_edge) * edge_ssim + self.log_var_edge)
        )
        return {
            "loss": loss,
            "nll": nll_mean.detach(),
            "bpd": bpd.detach(),
            "edge_ssim": edge_ssim.detach(),
        }
