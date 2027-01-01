"""Unified dataset loaders for WaveGuard-PixelFormer++.

Returns batches as `(x_uint8, x_norm, label)` where:
  - `x_uint8`: torch.uint8 tensor of shape (B, C, H, W) in [0, 255]
               (for exact integer wavelet lifting & lossless entropy coding)
  - `x_norm`:  torch.float32 tensor of shape (B, C, H, W) in [-1.0, 1.0]
               (for neural network forward passes)
  - `label`:   torch.int64 class label tensor of shape (B,)
"""

from __future__ import annotations

import os
import random
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DualTensorTransform:
    """Converts a PIL image into `(x_uint8, x_norm)` with identical spatial values."""

    def __call__(self, pic) -> Tuple[torch.Tensor, torch.Tensor]:
        x_uint8 = transforms.functional.pil_to_tensor(pic)  # (C, H, W), uint8 [0, 255]
        x_norm = x_uint8.to(torch.float32) / 127.5 - 1.0    # (C, H, W), float32 [-1, 1]
        return x_uint8, x_norm


def _build_dataset(name: str, root: str, train: bool, download: bool):
    name = name.lower()
    transform = DualTensorTransform()

    if name == "mnist":
        return datasets.MNIST(root=root, train=train, transform=transform, download=download)
    if name in ("fashion_mnist", "fashionmnist", "fmnist"):
        return datasets.FashionMNIST(root=root, train=train, transform=transform, download=download)
    if name in ("cifar10", "cifar-10"):
        return datasets.CIFAR10(root=root, train=train, transform=transform, download=download)
    raise ValueError(
        f"Unsupported dataset '{name}'. Supported: 'mnist', 'fashion_mnist', 'cifar10'."
    )


def dual_collate_fn(batch):
    """Collates `((x_uint8, x_norm), label)` items into batched tensors."""
    x_u8 = torch.stack([item[0][0] for item in batch], dim=0)
    x_norm = torch.stack([item[0][1] for item in batch], dim=0)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.int64)
    return x_u8, x_norm, labels


def get_dataloaders(
    dataset: str = "cifar10",
    data_dir: str = os.path.join("data", "raw"),
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42,
    download: bool = True,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> Tuple[DataLoader, DataLoader]:
    """Build reproducible train and test DataLoaders.

    Args:
        dataset: One of 'mnist', 'fashion_mnist', 'cifar10'.
        data_dir: Directory where raw datasets are stored/downloaded.
        batch_size: Batch size for both loaders.
        num_workers: DataLoader worker processes (0 is safest on Windows).
        seed: Random seed controlling shuffling and optional subsampling.
        download: Whether to download dataset if missing.
        max_train_samples: Optional cap for fast sanity-check runs.
        max_test_samples: Optional cap for fast sanity-check runs.

    Returns:
        (train_loader, test_loader)
    """
    set_seed(seed)
    os.makedirs(data_dir, exist_ok=True)

    train_ds = _build_dataset(dataset, data_dir, train=True, download=download)
    test_ds = _build_dataset(dataset, data_dir, train=False, download=download)

    if max_train_samples is not None:
        train_ds = Subset(train_ds, list(range(min(max_train_samples, len(train_ds)))))
    if max_test_samples is not None:
        test_ds = Subset(test_ds, list(range(min(max_test_samples, len(test_ds)))))

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=dual_collate_fn,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dual_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader
