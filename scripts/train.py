"""Unified Training Script for WaveGuard-PixelFormer++ & All 5 Baselines (Phase 4).

Supports both:
  - Real dataset training on Kaggle/Colab GPU (MNIST, Fashion-MNIST, CIFAR-10)
  - Fast synthetic `--smoke_test` mode to verify any model end-to-end without downloads
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines import (
    AutoregressiveMLP,
    CNNAutoencoder,
    GatedPixelCNN,
    PixelCNN,
    SmallCausalViT,
)
from eval.inpainting import make_inpainting_mask
from eval.metrics import count_parameters
from losses import DualWaveGuardLoss, FrequencyManifoldLoss, compute_bpd
from models import WaveGuardPixelFormer


def build_model(args: argparse.Namespace, in_channels: int, img_size: int) -> nn.Module:
    name = args.model.lower()
    if name == "ann_ar":
        return AutoregressiveMLP(in_channels, img_size, hidden_dim=128, num_hidden_layers=2, num_bins=args.num_bins)
    if name == "cnn_ae":
        return CNNAutoencoder(in_channels, base_channels=32, latent_channels=64)
    if name == "pixelcnn":
        return PixelCNN(in_channels, hidden_channels=64, num_layers=3, kernel_size=5, num_bins=args.num_bins)
    if name == "gated_pixelcnn":
        return GatedPixelCNN(in_channels, hidden_channels=64, num_layers=3, kernel_size=5, num_bins=args.num_bins)
    if name == "small_causal_vit":
        return SmallCausalViT(in_channels, img_size, patch_size=4, d_model=128, num_layers=3, num_heads=4, num_bins=args.num_bins)
    if name == "waveguard":
        return WaveGuardPixelFormer(
            in_channels=in_channels,
            levels=2,
            d_model=args.d_model,
            num_tf_layers=args.num_tf_layers,
            num_heads=4,
            hf_hidden_channels=args.hf_hidden,
            num_hf_layers=args.num_hf_layers,
            num_bins=args.num_bins,
            use_n2_adaptive_scan=args.use_n2,
            use_n3_border_context=args.use_n3,
            use_n4_cfg_gate=args.use_n4,
            use_n5_parallel=args.use_n5,
            num_phases=args.num_phases,
            use_n6_early_exit=args.use_n6,
            use_n7_linear_attn=args.use_n7,
            use_n10_qat=args.use_n10,
        )
    raise ValueError(f"Unknown model '{args.model}'.")


def _synthetic_loader(batch_size: int, num_batches: int, c: int, h: int, w: int):
    for _ in range(num_batches):
        x_u8 = torch.randint(0, 256, (batch_size, c, h, w), dtype=torch.uint8)
        x_norm = x_u8.to(torch.float32) / 127.5 - 1.0
        labels = torch.zeros(batch_size, dtype=torch.int64)
        yield x_u8, x_norm, labels


def train(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)

    if args.dataset.lower() in ("mnist", "fashion_mnist", "fmnist"):
        in_channels, img_size = 1, 28
    else:
        in_channels, img_size = 3, 32

    model = build_model(args, in_channels=in_channels, img_size=img_size).to(device)
    params = count_parameters(model)

    dual_loss = DualWaveGuardLoss(use_n8_dual_loss=args.use_n8).to(device)
    manifold_loss = FrequencyManifoldLoss().to(device)
    opt_params = list(model.parameters()) + (list(dual_loss.parameters()) if args.model == "waveguard" else [])
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr)

    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.smoke_test:
            loader = _synthetic_loader(args.batch_size, 2, in_channels, img_size, img_size)
        else:
            from data import get_dataloaders
            loader, _ = get_dataloaders(
                dataset=args.dataset,
                batch_size=args.batch_size,
                seed=args.seed + epoch,
                max_train_samples=args.max_train_samples,
            )

        total_loss, total_bpd, total_exit, steps = 0.0, 0.0, 0.0, 0
        progress = (epoch - 1) / max(args.epochs - 1, 1)

        for x_u8, x_norm, _ in loader:
            x_u8 = x_u8.to(device)
            x_norm = x_norm.to(device)
            optimizer.zero_grad()

            if args.model == "waveguard":
                mask_obs = (
                    make_inpainting_mask(x_u8.shape[0], img_size, img_size, mode="top_half", device=device)
                    if args.use_n3
                    else None
                )
                out = model(x_u8, mask_obs=mask_obs)
                losses = dual_loss(out.ll_logits, out.ll_target, out.hf_logits, out.hf_targets, epoch_progress=progress)
                loss = losses["loss"]
                if args.use_n9:
                    # Lightweight EMA/detached reference alignment during training
                    loss = loss + 0.05 * manifold_loss(out.z_global, out.z_global.detach())
                bpd = float(losses["bpd"].item())
                total_exit += out.avg_early_exit_ratio
            elif args.model == "cnn_ae":
                x_hat = model(x_norm)
                loss = F.mse_loss(x_hat, x_norm)
                bpd = 0.0
            else:
                logits = model(x_norm)
                targets = (
                    torch.div(x_u8.to(torch.int64) * args.num_bins, 256, rounding_mode="floor")
                    if args.num_bins != 256
                    else x_u8
                )
                loss = F.cross_entropy(logits, targets.to(torch.int64))
                bpd = float(compute_bpd(logits, targets).item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_bpd += bpd
            steps += 1

        row = {
            "model": args.model,
            "dataset": "synthetic" if args.smoke_test else args.dataset,
            "epoch": epoch,
            "loss": round(total_loss / max(steps, 1), 4),
            "bpd": round(total_bpd / max(steps, 1), 4),
            "avg_early_exit": round(total_exit / max(steps, 1), 4),
            "params": params,
            "device": str(device),
        }
        history.append(row)
        print(row)

    if args.out_csv:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    return history[-1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train WaveGuard-PixelFormer++ or Baselines")
    p.add_argument("--model", type=str, default="waveguard")
    p.add_argument("--dataset", type=str, default="cifar10")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_bins", type=int, default=256)
    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--num_tf_layers", type=int, default=2)
    p.add_argument("--hf_hidden", type=int, default=32)
    p.add_argument("--num_hf_layers", type=int, default=2)
    p.add_argument("--num_phases", type=int, default=2)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--out_csv", type=str, default="")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    for k in ("n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "n10"):
        p.add_argument(f"--use_{k}", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
