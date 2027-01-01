"""Cross-framework Benchmark (Part 2): TensorFlow Eager vs. @tf.function / XLA (N10).

Runs cleanly if TensorFlow is installed; otherwise prints a clear install message
and exits gracefully (0) so CI/local CPU environments without TF don't crash.
"""

from __future__ import annotations

import csv
import os
import time


def run_benchmark(
    batch_sizes: tuple[int, ...] = (1, 8, 16),
    img_size: int = 32,
    out_csv: str = os.path.join("results", "framework_benchmark_tensorflow.csv"),
    warmup: int = 2,
    runs: int = 5,
) -> list[dict]:
    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow is not installed in this environment. Install with `pip install tensorflow` (or run in Kaggle/Colab).")
        return []

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"

    class SimpleTFGatedBlock(tf.keras.Model):
        def __init__(self, channels: int = 64):
            super().__init__()
            self.conv = tf.keras.layers.Conv2D(channels * 2, kernel_size=3, padding="same")
            self.proj = tf.keras.layers.Conv2D(channels, kernel_size=1)

        def call(self, x):
            f, g = tf.split(self.conv(x), 2, axis=-1)
            return x + self.proj(tf.tanh(f) * tf.sigmoid(g))

    model = SimpleTFGatedBlock(channels=64)
    rows: list[dict] = []

    for mode in ("tf_eager", "tf_function_xla"):
        fn = model if mode == "tf_eager" else tf.function(model, jit_compile=True)
        for bs in batch_sizes:
            x = tf.random.normal((bs, img_size, img_size, 64))
            for _ in range(warmup):
                _ = fn(x)
            t0 = time.perf_counter()
            for _ in range(runs):
                _ = fn(x)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ms_batch = elapsed_ms / max(runs, 1)
            row = {
                "framework": mode,
                "device": device,
                "model": "GatedBlock_64ch",
                "batch_size": bs,
                "ms_per_batch": round(ms_batch, 3),
                "ms_per_image": round(ms_batch / bs, 3),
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
