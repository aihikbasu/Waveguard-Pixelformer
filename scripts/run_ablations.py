"""Automated 11-Row Master Ablation Runner (Row 0 -> Row 10, N1–N10).

Saves structured summary CSV to `results/ablation_master.csv`.
Run with `--smoke_test` locally to verify all 11 rows end-to-end in seconds,
or drop `--smoke_test` on Kaggle/Colab GPU to generate real paper tables!
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train import train

ABLATION_LADDER = [
    ("Row00_GatedPixelCNN_Baseline", dict(model="gated_pixelcnn")),
    ("Row01_+N1_WaveletRouting", dict(model="waveguard")),
    ("Row02_+N1_N2_AdaptiveScan", dict(model="waveguard", use_n2=True)),
    ("Row03_+N1_N2_N3_BBMC", dict(model="waveguard", use_n2=True, use_n3=True)),
    ("Row04_+N1_to_N4_CFGGate", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True)),
    ("Row05_+N1_to_N5_Checkerboard", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True, use_n5=True)),
    ("Row06_+N1_to_N6_EarlyExit", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True, use_n5=True, use_n6=True)),
    ("Row07_+N1_to_N7_LinearAttn", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True, use_n5=True, use_n6=True, use_n7=True)),
    ("Row08_+N1_to_N8_DualLoss", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True, use_n5=True, use_n6=True, use_n7=True, use_n8=True)),
    ("Row09_+N1_to_N9_ManifoldLoss", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True, use_n5=True, use_n6=True, use_n7=True, use_n8=True, use_n9=True)),
    ("Row10_Full_N1_to_N10_INT8QAT", dict(model="waveguard", use_n2=True, use_n3=True, use_n4=True, use_n5=True, use_n6=True, use_n7=True, use_n8=True, use_n9=True, use_n10=True)),
]


def _make_args(base: argparse.Namespace, overrides: dict) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(base))
    for k in ("n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9", "n10"):
        setattr(ns, f"use_{k}", False)
    ns.out_csv = ""
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def main() -> None:
    p = argparse.ArgumentParser(description="Run 11-row WaveGuard-PixelFormer++ ablation ladder")
    p.add_argument("--dataset", type=str, default="cifar10")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_bins", type=int, default=16)
    p.add_argument("--d_model", type=int, default=32)
    p.add_argument("--num_tf_layers", type=int, default=2)
    p.add_argument("--hf_hidden", type=int, default=16)
    p.add_argument("--num_hf_layers", type=int, default=2)
    p.add_argument("--num_phases", type=int, default=2)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--out_csv", type=str, default=os.path.join("results", "ablation_master.csv"))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    base = p.parse_args()

    rows: list[dict] = []
    for label, cfg in ABLATION_LADDER:
        print(f"\n=== Running {label} ===")
        res = train(_make_args(base, cfg))
        row = {"ablation": label, **res}
        rows.append(row)

    os.makedirs(os.path.dirname(base.out_csv) or ".", exist_ok=True)
    with open(base.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved 11-row ablation summary to: {base.out_csv}")


if __name__ == "__main__":
    main()
