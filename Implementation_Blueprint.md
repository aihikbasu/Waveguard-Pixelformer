# WaveGuard-PixelFormer++: Replanned Implementation Blueprint (10 Novelties)

This blueprint implements all **10 novelties** defined in [Research_Gaps_and_Novelties.md](Research_Gaps_and_Novelties.md) in a **two-tier modular codebase** so you can get working Stage 1 results fast, then cleanly toggle on Stage 2 novelties for the full journal paper.

---

## 1. Repository Folder Structure

```text
Waveguard-Pixelformer/
├── README.md
├── .gitignore
├── requirements.txt
├── Research_Gaps_and_Novelties.md
├── Implementation_Blueprint.md
│
├── configs/
│   ├── cifar10_baseline.yaml
│   ├── cifar10_core_n1_n2_n4_n5_n8.yaml   # Stage 1 (Conference Tier)
│   ├── cifar10_full_n1_to_n10.yaml        # Stage 2 (Journal Tier)
│   └── ablations/                         # One YAML per incremental step
│
├── data/
│   └── datasets.py                        # MNIST, Fashion-MNIST, CIFAR-10, MedMNIST, Kodak
│
├── baselines/
│   ├── ann_ar.py                          # Autoregressive MLP (ANN baseline)
│   ├── cnn_ae.py                          # Standard CNN Autoencoder
│   ├── pixelcnn.py                        # Classic Mask A/B PixelCNN
│   ├── gated_pixelcnn.py                  # Blind-spot-free Gated PixelCNN
│   └── small_causal_vit.py                # Pure O(N^2) patch Causal Transformer
│
├── models/
│   ├── wavelet.py                         # N1: Lossless Integer Lifting 2D DWT & IDWT
│   ├── ll_transformer.py                  # N1 + N7: Causal Transformer & O(N) Linear Mixer
│   ├── salience_router.py                 # N2: ANN/CNN Edge-Salience Scan Order Router
│   ├── border_encoder.py                  # N3: Observed-Only Border-Anchored Context (BBMC)
│   ├── cfg_gate.py                        # N4: SwiGLU Cross-Frequency Gate
│   ├── hf_pixelcnn.py                     # N1: Orientation-Matched Gated PixelCNN (LH/HL/HH)
│   ├── checkerboard.py                    # N5: 2-phase / 4-phase Parallel Block Masks & Decoder
│   ├── early_exit.py                      # N6: Entropy-Guided Early-Exit Gate
│   ├── qat_utils.py                       # N10: INT8 Quantization-Aware Causal Wrappers
│   └── waveguard_pixelformer.py           # Master model with flags: use_n1 .. use_n10
│
├── losses/
│   ├── dmll.py                            # Exact Discretized Mixture of Logistics / Categorical NLL
│   ├── dual_loss.py                       # N8: Uncertainty-weighted NLL + Edge-SSIM loss
│   └── manifold_loss.py                   # N9: Frequency-Manifold Consistency Regularizer
│
├── eval/
│   ├── metrics.py                         # BPD, PSNR, SSIM, FLOPs, Params, Exit%, Latency
│   ├── inpainting.py                      # Top-half / center / irregular mask evaluation (N2 + N3)
│   ├── downstream_anchor.py               # Synthetic vs. Real classifier accuracy test (N9)
│   └── entropy_coder.py                   # Lossless arithmetic round-trip verification
│
├── benchmarks/
│   ├── bench_pytorch.py                   # PyTorch Eager vs. torch.compile vs. INT8 QAT (N10)
│   └── bench_tensorflow.py                # TensorFlow Eager vs. @tf.function / XLA (N10)
│
├── scripts/
│   ├── train.py                           # Unified YAML-driven training script
│   ├── run_ablations.py                   # Runs full N1–N10 incremental ablation ladder
│   └── generate_plots.py                  # Paper-ready charts & LaTeX tables
│
├── tests/
│   ├── test_causality.py                  # Automated zero-leakage test (including N3 border mask!)
│   └── test_wavelet_lossless.py           # Asserts max|IDWT(DWT(x)) - x| == 0 on uint8 pixels
│
├── results/
└── paper/
```

---

## 2. Exact Module-Level Build Plan (6 Phases)

### Phase 0 — Scaffold & Automated Unit Tests *(Days 1–2)*
- Set up `requirements.txt`, `.gitignore`, `data/datasets.py`.
- Implement `models/wavelet.py` (**N1** integer lifting Haar DWT/IDWT) and `tests/test_wavelet_lossless.py`.
- Commit & push initial scaffold to `origin/main`.

### Phase 1 — All 5 Baselines + Causality Gate *(Days 3–5)*
- Implement `ann_ar.py`, `cnn_ae.py`, `pixelcnn.py`, `gated_pixelcnn.py`, `small_causal_vit.py`.
- Run `tests/test_causality.py` verifying changing future pixel `(i, j)` gives **exact zero gradient** at all earlier coordinates.
- Benchmark on **MNIST / Fashion-MNIST** (fast sanity checks).

### Phase 2 — Core Tier Novelties (Stage 1: N1, N2, N4, N5, N8) *(Days 6–10)*
- Wire flags `--use_n1`, `--use_n2`, `--use_n4`, `--use_n5`, `--use_n8` inside `waveguard_pixelformer.py`.
- Key shape contract on CIFAR-10 (`32×32×3`):
  - Level-1 DWT → `LL, LH, HL, HH` of `(B, 3, 16, 16)`
  - Level-2 DWT → `LL2` of `(B, 3, 8, 8)` → **64 tokens** (64×64 attention vs. 1024×1024 = **256× smaller**)
  - `CFG-Gate` fuses upsampled `Z_global` with each high-frequency subband
  - `checkerboard.py` decodes each subband in 2 or 4 parallel waves
- Run Stage 1 ablation table and save CSV results + checkpoints.

### Phase 3 — Advanced Tier Novelties (Stage 2: N3, N6, N7, N9, N10) *(Days 11–16)*
1. **`border_encoder.py` (N3):** Observed-only binary mask convolution encoder; add strict leakage test to `tests/test_causality.py` proving masked target pixels never enter the border stream.
2. **`early_exit.py` (N6):** Per-patch entropy gate after layer 2; log `% patches exited early` and effective FLOPs reduction.
3. **`ll_transformer.py` linear mode (N7):** Add `attn_type: "softmax" | "linear_local_global"`; benchmark memory scaling on `32×32`, `64×64`, `128×128`, `256×256`.
4. **`manifold_loss.py` (N9):** Moment-matching / cosine consistency loss in `LL` latent space; evaluate downstream classification accuracy with 0%, 10%, 20%, and 100% real anchor data (`eval/downstream_anchor.py`).
5. **`qat_utils.py` (N10):** PyTorch INT8 quantization-aware wrappers for masked convs and `CFG-Gate`; verify BPD degradation `< 0.03` bits/dim for significant latency/VRAM win.

### Phase 4 — Cross-Framework Systems Benchmark (N10) *(Days 17–18)*
- Compare identical blocks across batch sizes `1, 16, 64`:
  - **PyTorch:** Eager vs. `torch.compile` vs. INT8 QAT
  - **TensorFlow:** Eager vs. `@tf.function(jit_compile=True)` (XLA)
- Log forward ms, backward ms, peak VRAM (MB), and parallel decoding ms/image.

### Phase 5 — Auto-Generated Figures & Manuscript *(Days 19–22)*
Generate 6 publication-ready plots via `scripts/generate_plots.py`:
1. **BPD vs. Parameters** Pareto chart (all baselines + WaveGuard Core + Full++)
2. **Decoding Latency** bar chart (showing N5 + N6 speedup vs. Gated PixelCNN)
3. **Scaling Curve (32→256px)** proving N7 $O(N)$ vs. ViT $O(N^2)$ memory
4. **Top-Half & Irregular Inpainting Grid** (proving N2 + N3)
5. **Authentic-Anchor Accuracy Curve** (0%–100% real data, proving N9)
6. **PyTorch vs. TensorFlow/XLA vs. INT8** deployment benchmark chart

---

## 3. Master Ablation Matrix (For Reviewers & Mentor Sign-Off)

| Row | Active Novelties | Primary Metric Proving Value |
| :--- | :--- | :--- |
| 0 | Baseline: Gated PixelCNN | Reference BPD, Params, Latency |
| 1 | + **N1** (Wavelet Routing) | Attention Memory ↓, FLOPs ↓, BPD |
| 2 | + **N1, N2** (Adaptive Scan) | Inpainting PSNR/SSIM ↑ |
| 3 | + **N1, N2, N3** (BBMC Border) | Top-Half / Arbitrary Inpainting PSNR ↑ |
| 4 | + **N1–N4** (CFG-Gate) | Small-Data BPD ↓, Overfitting Gap ↓ |
| 5 | + **N1–N5** (Checkerboard) | Decoding Speedup (× faster) ↑ |
| 6 | + **N1–N6** (Early-Exit) | Avg FLOPs ↓, % Patches Early-Exited |
| 7 | + **N1–N7** (Linear LL Attn) | Peak VRAM ↓ at 128×128 / 256×256 |
| 8 | + **N1–N8** (Dual Loss) | Perceptual SSIM ↑ at fixed BPD |
| 9 | + **N1–N9** (Manifold Loss) | Synthetic Downstream Accuracy ↑ (0% real anchor) |
| 10 | **Full (N1–N10)** (INT8 QAT) | Edge Latency ↓, Model Size (MB) ↓, BPD preserved |
