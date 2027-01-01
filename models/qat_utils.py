"""Novelty N10: INT8 Quantization-Aware Training (QAT) Wrappers for Edge Causal Models.

Provides backend-independent straight-through estimator (STE) symmetric INT8
fake-quantization wrappers for Conv2d and Linear layers so masked convolutions,
CFG-Gate, and Transformers can be calibrated identically on CPU, CUDA, or edge targets.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quantize_int8(x: torch.Tensor, qmin: int = -127, qmax: int = 127) -> torch.Tensor:
    """Symmetric per-tensor INT8 fake quantization with straight-through gradient."""
    scale = x.detach().abs().max().clamp(min=1e-8) / float(qmax)
    x_q = torch.clamp(torch.round(x / scale), qmin, qmax) * scale
    return x + (x_q - x).detach()


class QATConv2d(nn.Module):
    """Wraps an existing nn.Conv2d with symmetric INT8 fake-quantization on weights & inputs."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = fake_quantize_int8(x)
        w_q = fake_quantize_int8(self.conv.weight)
        # Preserve MaskedConv2d binary mask if wrapped module defines one
        if hasattr(self.conv, "mask"):
            w_q = w_q * self.conv.mask
        return F.conv2d(
            x_q,
            w_q,
            self.conv.bias,
            self.conv.stride,
            self.conv.padding,
            self.conv.dilation,
            self.conv.groups,
        )


class QATLinear(nn.Module):
    """Wraps an existing nn.Linear with symmetric INT8 fake-quantization."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = fake_quantize_int8(x)
        w_q = fake_quantize_int8(self.linear.weight)
        if hasattr(self.linear, "mask"):
            w_q = w_q * self.linear.mask
        return F.linear(x_q, w_q, self.linear.bias)


def apply_qat_wrappers(module: nn.Module) -> nn.Module:
    """Recursively wrap Conv2d and Linear submodules in INT8 fake-quantization layers."""
    for name, child in list(module.named_children()):
        if isinstance(child, (QATConv2d, QATLinear)):
            continue
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QATConv2d(child))
        elif isinstance(child, nn.Linear):
            setattr(module, name, QATLinear(child))
        else:
            apply_qat_wrappers(child)
    return module


def estimate_model_size_mb(module: nn.Module, bits: int = 32) -> float:
    """Estimate parameter storage size in MB for FP32 (32-bit) vs. INT8 (8-bit)."""
    num_params = sum(p.numel() for p in module.parameters())
    bytes_total = num_params * (bits / 8.0)
    return bytes_total / (1024.0 * 1024.0)
