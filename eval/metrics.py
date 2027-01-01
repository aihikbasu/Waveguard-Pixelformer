"""Unified evaluation metrics for WaveGuard-PixelFormer++ (Phase 4).

Provides lightweight, dependency-free PyTorch implementations of:
  - Parameter count
  - PSNR (dB)
  - SSIM (windowed average)
  - Inference latency (ms / batch and ms / image)
"""

from __future__ import annotations

import math
import time
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute mean PSNR (in dB) between tensors of identical shape."""
    mse = F.mse_loss(pred.to(torch.float32), target.to(torch.float32)).item()
    if mse <= 1e-12:
        return 100.0
    return 20.0 * math.log10(data_range) - 10.0 * math.log10(mse)


def compute_ssim_simple(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 3,
) -> float:
    """Lightweight differentiable SSIM returning mean scalar score in [-1, 1]."""
    x = pred.to(torch.float32)
    y = target.to(torch.float32)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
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
    return float(ssim_map.mean().item())


@torch.no_grad()
def measure_latency_ms(
    fn: Callable[[], object],
    batch_size: int = 1,
    warmup: int = 3,
    runs: int = 10,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Measure average wall-clock latency in ms per call and ms per image."""
    for _ in range(warmup):
        fn()
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_batch = elapsed_ms / max(runs, 1)
    return {
        "ms_per_batch": ms_per_batch,
        "ms_per_image": ms_per_batch / max(batch_size, 1),
    }
