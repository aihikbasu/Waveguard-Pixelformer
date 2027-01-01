# WaveGuard-PixelFormer++

**Frequency-Matched, Adaptive, Linear-Complexity Causal CNN–Transformer Framework for Exact Pixel Modeling and Edge Image Processing.**

This repository implements **WaveGuard-PixelFormer++**, bridging **ANN → CNN → PixelCNN → Image Processing (Wavelets) → LLM-style Transformers** across **PyTorch** and **TensorFlow**, organized around **10 research gaps (2020–2026)** and **10 modular, ablation-tested novelties (N1–N10)**.

## Documentation
- [Research Gaps & 10 Novelties (G1–G10 → N1–N10)](Research_Gaps_and_Novelties.md)
- [Implementation Blueprint (Phases 0–5)](Implementation_Blueprint.md)

## Quick Start on Kaggle / Google Colab (Recommended GPU Workflow)

```python
!git clone https://github.com/aihikbasu/Waveguard-Pixelformer.git
%cd Waveguard-Pixelformer
!pip install -q -r requirements.txt
!pytest tests/ -v
```

### Run Real CIFAR-10 Experiments (GPU)
```bash
# 1. Core Tier (Stage 1 Conference Model: N1, N2, N4, N5, N8)
python scripts/train.py --model waveguard --dataset cifar10 --epochs 30 --batch_size 64 \
  --use_n2 --use_n4 --use_n5 --use_n8 --out_csv results/cifar10_core.csv

# 2. Full 10-Novelty Model (Stage 2 Journal Model: N1–N10)
python scripts/train.py --model waveguard --dataset cifar10 --epochs 30 --batch_size 64 \
  --use_n2 --use_n3 --use_n4 --use_n5 --use_n6 --use_n7 --use_n8 --use_n9 --use_n10 \
  --out_csv results/cifar10_full.csv

# 3. Full 11-Row Ablation Ladder
python scripts/run_ablations.py --dataset cifar10 --epochs 10 --batch_size 64 \
  --out_csv results/ablation_master.csv

# 4. Cross-Framework Benchmarks & Paper Figures
python benchmarks/bench_pytorch.py
python benchmarks/bench_tensorflow.py
python scripts/generate_plots.py
```

## Current Status
- [x] Phase 0: Repository scaffold, dataset loader, lossless integer Haar DWT (`models/wavelet.py`), and unit tests
- [x] Phase 1: All 5 baselines (`ANN-AR`, `CNN-AE`, `PixelCNN`, `GatedPixelCNN`, `SmallCausalViT`) + zero-leakage causality tests
- [x] Phase 2: Core Tier novelties (`N1, N2, N4, N5, N8`) + unit tests
- [x] Phase 3: Advanced Tier novelties (`N3, N6, N7, N9, N10`) + unit tests
- [x] Phase 4: Evaluation suite (`eval/`), unified trainer (`scripts/train.py`), 11-row ablation runner (`scripts/run_ablations.py`), and PyTorch/TF benchmarks
- [x] Plotting utility (`scripts/generate_plots.py`) + Kaggle/Colab launch commands
- [ ] Run full GPU training on Kaggle/Colab & draft IEEE paper once real benchmark CSVs are collected
