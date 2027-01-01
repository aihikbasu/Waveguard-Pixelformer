"""Automated zero-leakage causality unit tests for all Phase 1 causal baselines.

If any model leaks information from future pixels (or the target pixel itself),
its gradient with respect to those forbidden input positions will be non-zero.
Every test below asserts exact zero leakage (max abs grad == 0.0).
"""

import pytest
import torch

from baselines import (
    AutoregressiveMLP,
    CNNAutoencoder,
    GatedPixelCNN,
    PixelCNN,
    SmallCausalViT,
)
from losses import categorical_nll_loss, compute_bpd


def _check_pixel_causality(model: torch.nn.Module, shape: tuple[int, ...], cy: int, cx: int) -> None:
    model.eval()
    x = torch.randn(shape, requires_grad=True)
    logits = model(x)  # (B, num_bins, C, H, W)
    # Sum over batch, bins, and channels at target pixel (cy, cx)
    target = logits[:, :, :, cy, cx].sum()
    target.backward()

    grad = x.grad.abs()
    # Forbidden: strictly below cy
    if cy + 1 < shape[2]:
        assert grad[:, :, cy + 1 :, :].max().item() == 0.0, (
            f"{model.__class__.__name__} leaked from rows below ({cy}, {cx})!"
        )
    # Forbidden: same row cy, strictly right of cx
    if cx + 1 < shape[3]:
        assert grad[:, :, cy, cx + 1 :].max().item() == 0.0, (
            f"{model.__class__.__name__} leaked from cols right of ({cy}, {cx})!"
        )
    # Forbidden: target pixel itself (strict Mask A autoregressive rule)
    assert grad[:, :, cy, cx].max().item() == 0.0, (
        f"{model.__class__.__name__} leaked from target pixel ({cy}, {cx}) itself!"
    )


def test_pixelcnn_zero_leakage():
    model = PixelCNN(in_channels=3, hidden_channels=16, num_layers=2, kernel_size=5, num_bins=16)
    _check_pixel_causality(model, (2, 3, 12, 12), cy=6, cx=5)


def test_gated_pixelcnn_zero_leakage():
    model = GatedPixelCNN(in_channels=3, hidden_channels=16, num_layers=2, kernel_size=5, num_bins=16)
    _check_pixel_causality(model, (2, 3, 12, 12), cy=6, cx=5)


def test_gated_pixelcnn_no_blind_spot():
    """Verify upper-right pixel (cy-1, cx+2) IS visible to GatedPixelCNN (no blind spot!)."""
    torch.manual_seed(0)
    model = GatedPixelCNN(in_channels=1, hidden_channels=16, num_layers=2, kernel_size=5, num_bins=8)
    model.eval()
    x = torch.randn(1, 1, 12, 12, requires_grad=True)
    logits = model(x)
    logits[:, :, :, 6, 5].sum().backward()
    assert x.grad[0, 0, 5, 7].abs().item() > 0.0, "GatedPixelCNN has an upper-right blind spot!"


def test_ann_ar_zero_leakage():
    model = AutoregressiveMLP(in_channels=1, img_size=8, hidden_dim=64, num_hidden_layers=2, num_bins=8)
    _check_pixel_causality(model, (2, 1, 8, 8), cy=3, cx=4)


def test_small_causal_vit_patch_zero_leakage():
    """Output patch (gy, gx) must have ZERO gradient from itself or any later patch."""
    model = SmallCausalViT(
        in_channels=3, img_size=16, patch_size=4, d_model=32, num_layers=2, num_heads=4, num_bins=8
    )
    model.eval()
    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    logits = model(x)
    # Target patch (gy=1, gx=2) -> pixels rows [4:8], cols [8:12]
    logits[:, :, :, 4:8, 8:12].sum().backward()
    grad = x.grad.abs()
    assert grad[:, :, 8:, :].max().item() == 0.0, "CausalViT leaked from rows below patch!"
    assert grad[:, :, 4:8, 8:].max().item() == 0.0, "CausalViT leaked from target/future patch on same row!"


def test_cnn_ae_shapes():
    model = CNNAutoencoder(in_channels=3, base_channels=16, latent_channels=32)
    for size in (28, 32):
        x = torch.randn(2, 3, size, size)
        x_hat = model(x)
        assert x_hat.shape == x.shape
        assert x_hat.min().item() >= -1.0 and x_hat.max().item() <= 1.0


def test_bpd_loss_range():
    logits = torch.zeros(2, 256, 3, 8, 8)  # Uniform distribution => exact 8.0 BPD!
    targets = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
    nll = categorical_nll_loss(logits, targets)
    bpd = compute_bpd(logits, targets)
    assert abs(bpd.item() - 8.0) < 1e-4, f"Expected uniform 256-way BPD=8.0, got {bpd.item()}"
    assert nll.item() > 0.0
