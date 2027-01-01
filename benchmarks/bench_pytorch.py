"""Cross-framework Benchmark (Part 1): PyTorch Eager vs. torch.compile vs. INT8 QAT (N10).

Saves structured results to `results/framework_benchmark_pytorch.csv`.
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from baselines import GatedPixelCNN
from eval.metrics import count_parameters, measure_latency_ms
from models import WaveGuardPixelFormer, estimate_model_size_mb


def run_benchmark(
    batch_sizes: tuple[int, ...] = (1, 8, 16),
    img_size: int = 32,
    out_csv: str = os.path.join("results", "framework_benchmark_pytorch.csv"),
    warmup: int = 2,
    runs: int = 5,
) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    rows: list[dict] = []

    configs = [
        ("GatedPixelCNN_FP32", lambda: GatedPixelCNN(3, 64, 3, 5, 256), False),
        (
            "WaveGuard_Core_FP32",
            lambda: WaveGuardPixelFormer(3, 2, 64, 2, 4, 32, 2, 256, True, False, True, True, 2),
            True,
        ),
        (
            "WaveGuard_Full++_QAT_INT8",
            lambda: WaveGuardPixelFormer(
                3, 2, 64, 2, 4, 32, 2, 256, True, True, True, True, 2, True, 0.35, True, True
            ),
            True,
        ),
    ]

    for name, builder, expects_u8 in configs:
        model = builder().to(device).eval()
        params = count_parameters(model)
        bits = 8 if "INT8" in name else 32
        size_mb = estimate_model_size_mb(model, bits=bits)

        for bs in batch_sizes:
            if expects_u8:
                x = torch.randint(0, 256, (bs, 3, img_size, img_size), dtype=torch.uint8, device=device)
                mask = torch.ones((bs, 1, img_size, img_size), device=device)
                fn = lambda: model(x, mask_obs=mask)
            else:
                x = torch.randn((bs, 3, img_size, img_size), device=device)
                fn = lambda: model(x)

            timing = measure_latency_ms(fn, batch_size=bs, warmup=warmup, runs=runs, device=device)
            row = {
                "framework": "pytorch_eager",
                "device": str(device),
                "model": name,
                "batch_size": bs,
                "params": params,
                "est_size_mb": round(size_mb, 3),
                "ms_per_batch": round(timing["ms_per_batch"], 3),
                "ms_per_image": round(timing["ms_per_image"], 3),
            }
            rows.append(row)
            print(row)

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_csv}")
    return rows


if __name__ == "__main__":
    run_benchmark()
