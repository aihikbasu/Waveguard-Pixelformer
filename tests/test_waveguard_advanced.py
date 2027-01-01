"""Automated verification tests for Phase 3 Advanced Tier novelties (N3, N6, N7, N9, N10)."""

import torch

from losses import DualWaveGuardLoss, FrequencyManifoldLoss
from models import (
    BorderAnchoredEncoder,
    LLSubbandTransformer,
    WaveGuardPixelFormer,
    estimate_model_size_mb,
)


def test_border_encoder_n3_zero_target_leakage():
    """Replacing masked missing pixels (`mask_obs == 0`) with noise must yield IDENTICAL output."""
    torch.manual_seed(0)
    enc = BorderAnchoredEncoder(in_channels=3, out_channels=16, num_layers=2)
    enc.eval()

    x_a = torch.randn(2, 3, 16, 16)
    x_b = x_a.clone()
    # Top-half missing (target region): mask_obs == 0 on rows 0..7, 1 on rows 8..15
    mask_obs = torch.zeros(2, 1, 16, 16)
    mask_obs[:, :, 8:, :] = 1.0
    x_b[:, :, :8, :] = torch.randn(2, 3, 8, 16) * 50.0

    out_a = enc(x_a, mask_obs)
    out_b = enc(x_b, mask_obs)
    assert torch.equal(out_a, out_b), "BBMC border encoder leaked missing target pixels!"


def test_linear_attn_n7_zero_leakage():
    """O(N) causal linear attention must have ZERO gradient from future or target tokens."""
    model = LLSubbandTransformer(
        in_channels=3,
        d_model=32,
        num_layers=2,
        num_heads=4,
        num_bins=16,
        attn_type="linear_local_global",
    )
    model.eval()
    ll = torch.randn(2, 3, 8, 8, requires_grad=True)
    logits, z_global = model(ll)
    assert z_global.shape == (2, 32, 8, 8)
    logits[:, :, :, 3, 4].sum().backward()
    grad = ll.grad.abs()
    assert grad[:, :, 4:, :].max().item() == 0.0, "N7 linear attn leaked from rows below!"
    assert grad[:, :, 3, 4:].max().item() == 0.0, "N7 linear attn leaked from target/right col!"


def test_manifold_loss_n9():
    criterion = FrequencyManifoldLoss()
    z_real = torch.randn(4, 32, 8, 8)
    z_same = z_real.clone()
    z_diff = torch.randn(4, 32, 8, 8) * 3.0 + 2.0

    loss_same = criterion(z_same, z_real)
    loss_diff = criterion(z_diff, z_real)
    assert loss_same.item() < 1e-5, f"Identical features should have ~0 manifold loss, got {loss_same.item()}"
    assert loss_diff.item() > 1.0, "Drifted features should incur positive manifold loss!"


def test_full_n1_to_n10_waveguard_forward_backward():
    """Verify full 10-novelty model (N3 + N6 + N7 + N9 + N10 QAT) runs end-to-end cleanly."""
    x = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    mask_obs = torch.zeros(2, 1, 32, 32)
    mask_obs[:, :, 16:, :] = 1.0

    model = WaveGuardPixelFormer(
        in_channels=3,
        levels=2,
        d_model=32,
        num_tf_layers=2,
        num_heads=4,
        hf_hidden_channels=16,
        num_hf_layers=2,
        num_bins=16,
        use_n2_adaptive_scan=True,
        use_n3_border_context=True,
        use_n4_cfg_gate=True,
        use_n5_parallel=True,
        use_n6_early_exit=True,
        early_exit_threshold=0.5,
        use_n7_linear_attn=True,
        use_n10_qat=True,
    )
    out = model(x, mask_obs=mask_obs)
    assert 0.0 <= out.avg_early_exit_ratio <= 1.0

    dual_loss = DualWaveGuardLoss(use_n8_dual_loss=True)
    manifold_loss = FrequencyManifoldLoss()
    losses = dual_loss(out.ll_logits, out.ll_target, out.hf_logits, out.hf_targets, epoch_progress=0.1)
    total = losses["loss"] + 0.1 * manifold_loss(out.z_global, out.z_global.detach())
    assert torch.isfinite(total)
    total.backward()

    fp32_mb = estimate_model_size_mb(model, bits=32)
    int8_mb = estimate_model_size_mb(model, bits=8)
    assert abs((fp32_mb / int8_mb) - 4.0) < 1e-5
