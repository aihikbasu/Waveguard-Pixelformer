"""Inpainting mask generator & evaluation helper (evaluates Novelties N2 + N3)."""

from __future__ import annotations

import torch

from .metrics import compute_psnr, compute_ssim_simple


def make_inpainting_mask(
    batch_size: int,
    h: int,
    w: int,
    mode: str = "top_half",
    device: torch.device | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Return observed binary mask (B, 1, H, W): 1 = observed, 0 = missing/target.

    Modes:
        - 'top_half': top half missing (classic PixelCNN raster-scan failure case!)
        - 'bottom_half': bottom half missing
        - 'center': center 50% square cutout
        - 'irregular': random ~40% missing pixels
    """
    mask = torch.ones((batch_size, 1, h, w), dtype=torch.float32, device=device)
    if mode == "top_half":
        mask[:, :, : h // 2, :] = 0.0
    elif mode == "bottom_half":
        mask[:, :, h // 2 :, :] = 0.0
    elif mode == "center":
        y0, y1 = h // 4, (3 * h) // 4
        x0, x1 = w // 4, (3 * w) // 4
        mask[:, :, y0:y1, x0:x1] = 0.0
    elif mode == "irregular":
        gen = torch.Generator(device=device).manual_seed(seed)
        rand = torch.rand((batch_size, 1, h, w), generator=gen, device=device)
        mask = (rand > 0.4).to(torch.float32)
    else:
        raise ValueError(
            f"Unsupported mask mode '{mode}'. Use 'top_half', 'bottom_half', 'center', or 'irregular'."
        )
    return mask


def evaluate_inpainting_metrics(
    pred_01: torch.Tensor,
    target_01: torch.Tensor,
    mask_obs: torch.Tensor,
) -> dict[str, float]:
    """Compute PSNR and SSIM strictly blended on reconstructed images (observed kept exact)."""
    blended = pred_01 * (1.0 - mask_obs) + target_01 * mask_obs
    return {
        "psnr_db": compute_psnr(blended, target_01, data_range=1.0),
        "ssim": compute_ssim_simple(blended, target_01, data_range=1.0),
    }
