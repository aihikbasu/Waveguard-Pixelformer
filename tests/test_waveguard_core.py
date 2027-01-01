"""Automated verification tests for Phase 2 Core Tier novelties (N1, N2, N4, N5, N8)."""

import pytest
import torch

from losses import DualWaveGuardLoss
from models import (
    LLSubbandTransformer,
    SalienceScanRouter,
    SubbandHFPixelCNN,
    WaveGuardPixelFormer,
    build_scan_order_bank,
)


def test_scan_order_bank_are_valid_permutations():
    bank = build_scan_order_bank(8, 8)
    assert bank.shape == (4, 64)
    expected = torch.arange(64)
    for k in range(4):
        assert torch.equal(torch.sort(bank[k]).values, expected), f"Order {k} is not a valid permutation!"


def test_salience_router_forward():
    router = SalienceScanRouter(in_channels=3)
    ll = torch.randn(4, 3, 8, 8)
    weights, order_idx, perm = router(ll)
    assert weights.shape == (4, 4)
    assert 0 <= order_idx < 4
    assert perm.shape == (64,)


def test_ll_transformer_zero_leakage():
    model = LLSubbandTransformer(in_channels=3, d_model=32, num_layers=2, num_heads=4, num_bins=16)
    model.eval()
    ll = torch.randn(2, 3, 8, 8, requires_grad=True)
    logits, z_global = model(ll)
    assert z_global.shape == (2, 32, 8, 8)
    # Target token at (row=3, col=4) -> flat index 28
    logits[:, :, :, 3, 4].sum().backward()
    grad = ll.grad.abs()
    assert grad[:, :, 4:, :].max().item() == 0.0, "LLTransformer leaked from rows below!"
    assert grad[:, :, 3, 4:].max().item() == 0.0, "LLTransformer leaked from target or right col!"


def test_checkerboard_parallel_zero_intra_phase_leakage():
    """Verify phase-p predictions have ZERO gradient from phase >= p pixels (including self!)."""
    torch.manual_seed(0)
    for num_phases in (2, 4):
        hf_net = SubbandHFPixelCNN(
            in_channels=3,
            global_channels=32,
            hidden_channels=16,
            num_layers=2,
            orientation="LH",
            num_bins=8,
            use_n4_cfg_gate=True,
            use_n5_parallel=True,
            num_phases=num_phases,
        )
        hf_net.eval()
        sub = torch.randn(2, 3, 8, 8, requires_grad=True)
        z_g = torch.randn(2, 32, 4, 4)
        logits = hf_net(sub, z_g)

        # Phase 0 pixel at (0, 0) must have ZERO gradient from ALL pixels in subband
        logits[:, :, :, 0, 0].sum().backward()
        assert sub.grad.abs().max().item() == 0.0, (
            f"Checkerboard (phases={num_phases}) phase-0 leaked from HF subband!"
        )

        # Phase 1 pixel at (0, 1) must have ZERO gradient from itself (0, 1)
        sub.grad.zero_()
        logits2 = hf_net(sub, z_g)
        logits2[:, :, :, 0, 1].sum().backward()
        assert sub.grad[:, :, 0, 1].abs().max().item() == 0.0, (
            f"Checkerboard (phases={num_phases}) phase-1 leaked from itself!"
        )


@pytest.mark.parametrize(
    "flags",
    [
        dict(use_n2_adaptive_scan=False, use_n4_cfg_gate=False, use_n5_parallel=False),
        dict(use_n2_adaptive_scan=True, use_n4_cfg_gate=False, use_n5_parallel=False),
        dict(use_n2_adaptive_scan=True, use_n4_cfg_gate=True, use_n5_parallel=False),
        dict(use_n2_adaptive_scan=True, use_n4_cfg_gate=True, use_n5_parallel=True),
    ],
)
def test_waveguard_ablation_flags_and_dual_loss(flags):
    x = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.uint8)
    model = WaveGuardPixelFormer(
        in_channels=3,
        levels=2,
        d_model=32,
        num_tf_layers=2,
        num_heads=4,
        hf_hidden_channels=16,
        num_hf_layers=2,
        num_bins=16,
        **flags,
    )
    out = model(x)
    assert out.ll_logits.shape == (2, 16, 3, 8, 8)
    assert len(out.hf_logits) == 2

    criterion = DualWaveGuardLoss(use_n8_dual_loss=True)
    losses = criterion(out.ll_logits, out.ll_target, out.hf_logits, out.hf_targets, epoch_progress=0.25)
    assert torch.isfinite(losses["loss"])
    assert losses["bpd"].item() > 0.0
    losses["loss"].backward()
