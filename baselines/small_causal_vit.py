"""Baseline 5: Patch-based Small Causal Vision Transformer (GPT-style O(N^2) attention).

Splits image into non-overlapping p x p patches, prepends a learned <BOS> token,
drops the final patch token before self-attention, and applies strict upper-triangular
causal masking so patch t is predicted strictly from patches 0 .. t-1.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class SmallCausalViT(nn.Module):
    """Pure O(N^2) patch-based causal Transformer baseline."""

    def __init__(
        self,
        in_channels: int = 3,
        img_size: int = 32,
        patch_size: int = 4,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        num_bins: int = 256,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size}).")
        self.in_channels = in_channels
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid
        self.num_bins = num_bins
        patch_dim = in_channels * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.bos_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [_CausalTransformerBlock(d_model, num_heads) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, patch_dim * num_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns categorical logits of shape (B, num_bins, C, H, W)."""
        b, c, h, w = x.shape
        if c != self.in_channels or h != self.img_size or w != self.img_size:
            raise ValueError(
                f"Expected input (B, {self.in_channels}, {self.img_size}, {self.img_size}), "
                f"got {tuple(x.shape)}."
            )
        p = self.patch_size
        g = self.grid

        # Patchify: (B, C, g, p, g, p) -> (B, g*g, C*p*p)
        patches = x.view(b, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, c * p * p)
        tokens = self.patch_embed(patches)

        # Autoregressive right-shift: prepend <BOS>, drop last patch
        bos = self.bos_token.expand(b, -1, -1)
        tokens = torch.cat([bos, tokens[:, :-1, :]], dim=1) + self.pos_embed

        seq_len = tokens.shape[1]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=tokens.device, dtype=torch.bool), diagonal=1
        )
        for block in self.blocks:
            tokens = block(tokens, causal_mask)
        tokens = self.norm(tokens)

        out = self.head(tokens)  # (B, g*g, C*p*p*num_bins)
        out = out.view(b, g, g, c, p, p, self.num_bins)
        out = out.permute(0, 6, 3, 1, 4, 2, 5).contiguous().view(b, self.num_bins, c, h, w)
        return out
