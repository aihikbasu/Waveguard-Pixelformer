"""Novelty N1: Lightweight Causal Transformer for the coarse LL wavelet subband.

On a 32x32 CIFAR-10 image with 2-level integer Haar DWT, LL2 has spatial size 8x8
(64 tokens total), shrinking the attention matrix from 1024x1024 down to 64x64
(256x smaller). Supports both exact LL2 causal likelihood prediction and global
structural feature extraction `z_global` for conditioning high-frequency PixelCNNs.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _build_2d_sinusoidal_pos_embed(h: int, w: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Create (1, h*w, d_model) 2D sinusoidal positional embeddings."""
    if d_model % 4 != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by 4 for 2D sin/cos embeddings.")
    half = d_model // 2
    quarter = half // 2

    y_pos = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1)
    x_pos = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / quarter)
    )

    pe_y = torch.cat([torch.sin(y_pos * div), torch.cos(y_pos * div)], dim=-1)  # (h, half)
    pe_x = torch.cat([torch.sin(x_pos * div), torch.cos(x_pos * div)], dim=-1)  # (w, half)

    pe_y_grid = pe_y.unsqueeze(1).expand(h, w, half)
    pe_x_grid = pe_x.unsqueeze(0).expand(h, w, half)
    pe = torch.cat([pe_y_grid, pe_x_grid], dim=-1).reshape(1, h * w, d_model)
    return pe


class _CausalSelfAttnBlock(nn.Module):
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


class LLSubbandTransformer(nn.Module):
    """Compact causal Transformer operating solely on the low-frequency LL subband."""

    def __init__(
        self,
        in_channels: int = 3,
        d_model: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        num_bins: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by 4.")
        self.in_channels = in_channels
        self.d_model = d_model
        self.num_bins = num_bins

        self.in_proj = nn.Linear(in_channels, d_model)
        self.bos_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList(
            [_CausalSelfAttnBlock(d_model, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.logit_head = nn.Linear(d_model, in_channels * num_bins)

    def forward(
        self,
        ll_norm: torch.Tensor,
        scan_order: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on normalized LL subband.

        Args:
            ll_norm: Float tensor (B, C, H, W) in roughly [-1, 1].
            scan_order: Optional 1D int64 permutation of length H*W (from N2 Salience Router).

        Returns:
            ll_logits: (B, num_bins, C, H, W) strictly causal logits predicting LL.
            z_global:  (B, d_model, H, W) causal global feature map for conditioning HF subbands.
        """
        b, c, h, w = ll_norm.shape
        n = h * w

        tokens = ll_norm.permute(0, 2, 3, 1).reshape(b, n, c)  # (B, N, C)
        pos = _build_2d_sinusoidal_pos_embed(h, w, self.d_model, ll_norm.device)

        if scan_order is not None:
            # Reorder both token content and 2D positional embedding by selected scan order
            tokens = tokens.index_select(dim=1, index=scan_order)
            pos = pos.index_select(dim=1, index=scan_order)

        emb = self.in_proj(tokens)
        # Autoregressive right-shift: prepend <BOS>, drop last token
        bos = self.bos_token.expand(b, -1, -1)
        seq = torch.cat([bos, emb[:, :-1, :]], dim=1) + pos

        causal_mask = torch.triu(
            torch.ones(n, n, device=ll_norm.device, dtype=torch.bool), diagonal=1
        )
        for blk in self.blocks:
            seq = blk(seq, causal_mask)
        seq = self.norm(seq)  # (B, N, d_model)

        if scan_order is not None:
            inv_order = torch.argsort(scan_order)
            seq = seq.index_select(dim=1, index=inv_order)

        ll_logits = self.logit_head(seq)  # (B, N, C * num_bins)
        ll_logits = (
            ll_logits.view(b, h, w, c, self.num_bins)
            .permute(0, 4, 3, 1, 2)
            .contiguous()
        )
        z_global = seq.permute(0, 2, 1).contiguous().view(b, self.d_model, h, w)
        return ll_logits, z_global
