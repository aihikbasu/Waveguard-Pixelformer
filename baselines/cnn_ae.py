"""Baseline 2: Standard CNN Autoencoder (non-causal baseline).

Purpose: Measures local spatial representation / reconstruction quality (PSNR, SSIM)
without exact autoregressive probability estimation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CNNAutoencoder(nn.Module):
    """Compact symmetric CNN encoder-decoder supporting 28x28 and 32x32 inputs."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32, latent_channels: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, latent_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, base_channels * 2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                base_channels, in_channels, kernel_size=4, stride=2, padding=1
            ),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstructs input image in [-1, 1] with exact input (B, C, H, W) shape."""
        z = self.encoder(x)
        x_hat = self.decoder(z)
        if x_hat.shape[-2:] != x.shape[-2:]:
            x_hat = nn.functional.interpolate(
                x_hat, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return x_hat
