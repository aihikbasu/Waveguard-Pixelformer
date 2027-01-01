"""Auto-generate publication-ready charts from CSV logs in `results/`.

Reads:
  - `results/ablation_master.csv` (or falls back to `results/smoke_ablation.csv`)
  - `results/framework_benchmark_pytorch.csv`

Exports high-DPI PNG figures into `results/figures/`.
"""

from __future__ import annotations

import csv
import os


def _read_csv(path: str) -> list[dict]:
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def generate_all_plots(out_dir: str = os.path.join("results", "figures")) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed. Run `pip install matplotlib` (or run on Kaggle/Colab).")
        return

    os.makedirs(out_dir, exist_ok=True)

    # 1. Ablation Ladder (Params & BPD)
    ablation_path = os.path.join("results", "ablation_master.csv")
    if not os.path.exists(ablation_path):
        ablation_path = os.path.join("results", "smoke_ablation.csv")

    if os.path.exists(ablation_path):
        rows = _read_csv(ablation_path)
        labels = [r["ablation"].split("_", 1)[0] for r in rows]
        bpds = [float(r["bpd"]) for r in rows]
        params_k = [float(r["params"]) / 1000.0 for r in rows]

        fig, ax1 = plt.subplots(figsize=(10, 4.8))
        ax1.bar(labels, params_k, color="#3b82f6", alpha=0.75, label="Parameters (K)")
        ax1.set_ylabel("Parameters (K)", color="#1d4ed8")
        ax1.tick_params(axis="x", rotation=30)

        ax2 = ax1.twinx()
        ax2.plot(labels, bpds, color="#dc2626", marker="o", linewidth=2.0, label="BPD (lower is better)")
        ax2.set_ylabel("Bits Per Dimension (BPD)", color="#dc2626")

        fig.suptitle(f"WaveGuard-PixelFormer++ Ablation Ladder ({os.path.basename(ablation_path)})")
        fig.tight_layout()
        out_path = os.path.join(out_dir, "ablation_ladder.png")
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved: {out_path}")

    # 2. PyTorch Benchmark (Latency & Estimated Size)
    bench_path = os.path.join("results", "framework_benchmark_pytorch.csv")
    if os.path.exists(bench_path):
        rows = _read_csv(bench_path)
        bs16 = [r for r in rows if int(r["batch_size"]) == 16] or rows[-3:]
        names = [r["model"] for r in bs16]
        lat = [float(r["ms_per_image"]) for r in bs16]
        sizes = [float(r["est_size_mb"]) for r in bs16]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
        ax1.bar(names, lat, color=["#64748b", "#2563eb", "#059669"])
        ax1.set_title("Latency (ms / image, lower is better)")
        ax1.set_ylabel("ms / image")
        ax1.tick_params(axis="x", rotation=18)

        ax2.bar(names, sizes, color=["#64748b", "#2563eb", "#059669"])
        ax2.set_title("Estimated Model Size (MB, lower is better)")
        ax2.set_ylabel("Size (MB)")
        ax2.tick_params(axis="x", rotation=18)

        fig.suptitle("WaveGuard-PixelFormer++ vs. GatedPixelCNN Efficiency")
        fig.tight_layout()
        out_path = os.path.join(out_dir, "efficiency_benchmark.png")
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_all_plots()
