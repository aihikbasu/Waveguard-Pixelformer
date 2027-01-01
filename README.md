# WaveGuard-PixelFormer++

**Frequency-Matched, Adaptive, Linear-Complexity Causal CNN–Transformer Framework for Exact Pixel Modeling and Edge Image Processing.**

This repository implements **WaveGuard-PixelFormer++**, bridging **ANN → CNN → PixelCNN → Image Processing (Wavelets) → LLM-style Transformers** across **PyTorch** and **TensorFlow**, organized around **10 research gaps (2020–2026)** and **10 modular, ablation-tested novelties (N1–N10)**.

## Documentation
- [Research Gaps & 10 Novelties](Research_Gaps_and_Novelties.md)
- [Implementation Blueprint (Phases 0–5)](Implementation_Blueprint.md)

## Quick Start (Phase 0)

```bash
pip install -r requirements.txt
pytest tests/test_wavelet_lossless.py
```

## Project Structure

```text
Waveguard-Pixelformer/
├── data/               # Unified dataset loaders (MNIST, Fashion-MNIST, CIFAR-10, MedMNIST)
├── models/             # Lossless wavelet lifting & WaveGuard-PixelFormer++ modules (N1–N10)
├── baselines/          # ANN, CNN, PixelCNN, Gated PixelCNN, Small Causal ViT (Phase 1)
├── losses/             # Exact NLL/DMoL, Dual Edge-SSIM (N8), Manifold Loss (N9)
├── eval/               # BPD, PSNR, SSIM, inpainting, entropy coding
├── benchmarks/         # PyTorch vs. TensorFlow/XLA profiling
├── tests/              # Automated lossless wavelet & causality unit tests
└── results/            # Logged CSV metrics and paper figures
```

## Current Status
- [x] Phase 0: Repository scaffold, dataset loader, lossless Integer Haar/S-transform 2D DWT (`models/wavelet.py`), and unit tests
- [ ] Phase 1: Baselines (`ANN`, `CNN`, `PixelCNN`, `Gated PixelCNN`, `Small Causal ViT`) + causality unit tests
- [ ] Phase 2: Core Tier novelties (`N1, N2, N4, N5, N8`)
- [ ] Phase 3: Advanced Tier novelties (`N3, N6, N7, N9, N10`)
- [ ] Phase 4: Evaluation suite & PyTorch vs. TensorFlow/XLA benchmark
- [ ] Phase 5: Auto-generated plots & IEEE LaTeX manuscript
