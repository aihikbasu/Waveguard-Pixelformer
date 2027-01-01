"""Automated unit tests verifying exact zero-loss integer Haar lifting (N1)."""

import pytest
import torch

from models.wavelet import (
    IntegerHaarDWT2D,
    integer_dwt2d,
    integer_idwt2d,
    multilevel_integer_dwt2d,
    multilevel_integer_idwt2d,
)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 28, 28),   # MNIST single sample
        (4, 3, 32, 32),   # CIFAR-10 batch
        (2, 3, 64, 64),   # Higher-res RGB
        (2, 1, 128, 128), # Medical-scale grayscale
    ],
)
def test_single_level_exact_roundtrip(shape):
    torch.manual_seed(42)
    x = torch.randint(0, 256, shape, dtype=torch.uint8)
    ll, lh, hl, hh = integer_dwt2d(x)

    assert ll.dtype == torch.int32
    assert ll.shape == (shape[0], shape[1], shape[2] // 2, shape[3] // 2)

    x_rec = integer_idwt2d(ll, lh, hl, hh, output_dtype=torch.uint8)
    assert torch.equal(x, x_rec), f"Max error: {(x.int() - x_rec.int()).abs().max().item()}"


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_multilevel_exact_roundtrip(levels):
    torch.manual_seed(123)
    x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    ll_final, high_freqs = multilevel_integer_dwt2d(x, levels=levels)

    assert len(high_freqs) == levels
    assert ll_final.shape == (4, 3, 32 // (2 ** levels), 32 // (2 ** levels))

    x_rec = multilevel_integer_idwt2d(ll_final, high_freqs, output_dtype=torch.uint8)
    assert (x.to(torch.int32) - x_rec.to(torch.int32)).abs().max().item() == 0


def test_extreme_boundary_pixels():
    """Tests worst-case 0/255 alternating checkerboard patterns (max +/-255 diffs)."""
    x = torch.tensor(
        [[[[0, 255, 0, 255], [255, 0, 255, 0], [0, 0, 255, 255], [255, 255, 0, 0]]]],
        dtype=torch.uint8,
    )
    dwt = IntegerHaarDWT2D(levels=2)
    ll, hfs = dwt(x)
    x_rec = dwt.inverse(ll, hfs, output_dtype=torch.uint8)
    assert torch.equal(x, x_rec)


def test_rejects_float_and_odd_dims():
    x_float = torch.randn(2, 3, 32, 32)
    with pytest.raises(TypeError):
        integer_dwt2d(x_float)

    x_odd = torch.randint(0, 256, (1, 1, 31, 32), dtype=torch.uint8)
    with pytest.raises(ValueError):
        integer_dwt2d(x_odd)

    x_not_div4 = torch.randint(0, 256, (1, 1, 30, 30), dtype=torch.uint8)
    with pytest.raises(ValueError):
        multilevel_integer_dwt2d(x_not_div4, levels=2)
