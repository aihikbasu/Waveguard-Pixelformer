# Research Blueprint (Replanned): 10-Gap, 10-Novelty WaveGuard-PixelFormer++

**Prepared for:** Mentor Shubhasri Roy  
**Working Paper Title:** *WaveGuard-PixelFormer++: A Frequency-Matched, Adaptive, Linear-Complexity Causal CNN–Transformer Framework for Exact Pixel Modeling and Edge Image Processing*

---

## 1. How Every Topic in Your Mentor's Notes Connects

| Mentor Topic | Role in This Paper |
| :--- | :--- |
| **ANN (MLP)** | Autoregressive baseline + lightweight `Salience Router` (N2) & `Early-Exit Gate` (N6) |
| **CNN** | Local inductive bias, orientation-matched high-frequency extractors, & observed-region border encoder (N3) |
| **PixelCNN** | Exact pixel-level causal likelihood estimation $P(x_i \mid x_{<i})$ via masked convolutions |
| **Image Processing** | Lossless Integer Wavelet Lifting (N1), edge-salience maps (N2), SSIM/PSNR/lossless compression/inpainting |
| **Transformers (in LLMs)** | Coarse-scale global attention adapted from next-token LLMs (N1) + $O(N)$ linear global-local mixing (N7) |
| **PyTorch & TensorFlow** | Primary implementation in **PyTorch** (`torch.compile` + INT8 QAT) + benchmark against **TensorFlow/XLA** (N10) |

---

## 2. Expanded 2020–2026 Literature Gaps (G1–G10)

| Gap ID | Paper / Research Area | Year | What Exists Today | Unresolved Research Gap |
| :--- | :--- | :--- | :--- | :--- |
| **G1** | **PixelCNN / RCA-PixelCNN** (*MDPI*) | 2023 | Residual Causal Attention patches blind spots | Fixed **raster-scan order** creates 1D bias on 2D images, fails on top-half inpainting, and compounds early errors |
| **G2** | **59K-Param Pixel-by-Pixel Codec** (*arXiv*) | 2022 | Tiny causal CNN with parallel decoding | Speed gained only by sacrificing global semantic context and texture fidelity |
| **G3** | **Duplex Neural Networks** (*IEEE Access*) | 2021 | Joint pixel + context prediction for lossless coding | Single-scale flat spatial processing entangles global layout with high-frequency noise |
| **G4** | **VAR: Visual Autoregressive Modeling** (*NeurIPS 2024 Best Paper*, `arXiv:2404.02905`) | 2024 | Coarse-to-fine *next-scale* Transformer prediction | Requires heavy **lossy VQ-VAE discrete tokenizers** and massive GPU scale; unsuitable for exact lossless/small-data tasks |
| **G5** | **Wavelets Are All You Need for AR Generation** (*arXiv*) | 2024–2025 | Uses wavelet subbands as tokens for causal Transformers | Treats every frequency subband uniformly with expensive Transformer self-attention |
| **G6** | **RAR** (2024) & **XTRA** (2024–2025) | 2024–2025 | Randomized AR order & block-causal masking | Random order destabilizes small-dataset training; uniform blocks waste compute on flat background regions |
| **G7** | **LLMs for Lossless Image Compression** (*NeurIPS 2025*) | 2025 | Extends PixelCNN's next-pixel idea into LLM space | Massive parameter count, memory bandwidth, and latency make real-time/edge deployment infeasible |
| **G8** | **CNN–Transformer Hybrids** (General Vision) | 2023–2026 | Fuses local CNN bias with global self-attention | $O(N^2)$ attention bottleneck at higher resolutions, latency mismatch, and overfitting on small datasets |
| **G9** | **Synthetic Data / "Authentic Anchor" Gap** (*PixelCNN Augmentation Studies*) | 2024–2026 | PixelCNN generates byte/pixel-level synthetic samples | Optimizes raw pixel likelihood instead of semantic manifolds; downstream models collapse without 15–20% real anchor data |
| **G10** | **Edge / Hardware Causal Incompatibility** (*Edge & Memristive PixelCNN Studies*) | 2025–2026 | Explores analog/hardware acceleration for gated causal cells | Standard digital frameworks lack quantization-aware, compiler-friendly causal kernels for edge deployment |

---

## 3. Replanned 10 Novelties (Organized Into 3 Pillars)

Every novelty maps **1-to-1** to a concrete gap above and can be toggled on/off independently in ablation experiments.

### Pillar A — Representation & Causal Topology

| ID | Novelty Name | Solves Gap | Technical Mechanism (Exact Idea) | Tier |
| :--- | :--- | :--- | :--- | :--- |
| **N1** | **Asymmetric Frequency-Matched Routing (Lossless Integer Lifting DWT)** | G3, G4, G5 | Exact reversible integer Haar lifting splits the image into `LL` (global structure → tiny Transformer) and `LH/HL/HH` (edges/textures → orientation-matched Gated PixelCNN). Zero codebook loss; 4–256× smaller attention map. | **Core** |
| **N2** | **Content-Adaptive Hilbert/Salience Causal Ordering** | G1, G6 | A tiny ANN/CNN edge-salience scorer on `LL` selects per-block from a small dictionary of 2D structure-preserving scan orders (4-direction diagonal sweeps + Hilbert curve) via Gumbel-Softmax—eliminating raster bias without random-order instability. | **Core** |
| **N3** | **Bidirectional Border-Anchored Multi-Stream Context (BBMC)** | G1 | For conditional/inpainting tasks, a lightweight bidirectional CNN encodes *strictly observed* pixels only (hard-masked out of target pixels to guarantee zero leakage) and injects border anchors into the causal decoder—solving top-half & arbitrary-mask failure. | **Advanced** |

### Pillar B — Architecture, Efficiency & Decoding

| ID | Novelty Name | Solves Gap | Technical Mechanism (Exact Idea) | Tier |
| :--- | :--- | :--- | :--- | :--- |
| **N4** | **Cross-Frequency Gated Fusion (CFG-Gate)** | G2, G8 | SwiGLU-inspired gate fuses causally upsampled Transformer context $Z_{\text{global}} \uparrow$ with high-frequency PixelCNN residuals $F_{\text{hf}}$: $G = \sigma(W_g[Z_{\text{global}}\uparrow, F_{\text{hf}}])$, suppressing noisy high-freq hallucinations and preventing small-data overfitting. | **Core** |
| **N5** | **Checkerboard–Wavelet Parallel Block Decoding** | G2, G4, G7 | Partitions each high-frequency subband into 2-phase or 4-phase checkerboard groups conditioned on `LL` and opposite-phase neighbors, cutting decoding from $O(H\cdot W)$ sequential steps to **$O(K \cdot \log N)$ parallel waves**. | **Core** |
| **N6** | **Dynamic Entropy-Guided Early-Exit (Adaptive Depth Routing)** | G6, G7 | Lightweight ANN confidence head attached after block 2 computes predicted entropy $\hat{H}(x)$. Flat/low-entropy patches (sky, uniform backgrounds) **exit early**, saving FLOPs & latency; only complex edges/textures run all layers. | **Advanced** |
| **N7** | **Linear-Cost Local-Global LL Attention (Gated-Linear Mixer)** | G8 | Replaces quadratic $O(N^2)$ softmax attention on the `LL` subband with a hybrid depthwise-causal-conv + linear kernel attention block, reducing scaling from $O(N^2)$ to **$O(N)$** for higher-resolution medical/Kodak images (128×128 / 256×256+). | **Advanced** |

### Pillar C — Training, Calibration & Deployment

| ID | Novelty Name | Solves Gap | Technical Mechanism (Exact Idea) | Tier |
| :--- | :--- | :--- | :--- | :--- |
| **N8** | **Dual-Objective Exact NLL + Uncertainty-Weighted Edge-SSIM Loss** | G3, G4, G7 | Combines exact discretized NLL (DMoL/categorical) across all subbands with a cosine-annealed, homoscedastic-uncertainty-weighted **Edge-SSIM** loss strictly on the `LL` branch—sharp semantics without breaking exact lossless probabilities. | **Core** |
| **N9** | **Frequency-Manifold Consistency Regularizer (Anti-Drift Loss)** | G9 | Aligns `LL` latent feature distributions of generated/reconstructed images against real images via lightweight cosine/moment-matching loss in wavelet feature space, preventing semantic collapse on small datasets (e.g., MedMNIST) and reducing authentic-anchor reliance. | **Advanced** |
| **N10** | **INT8 Quantization-Aware Causal Kernels & Cross-Framework Compiler Study** | G7, G10 | Applies fake-quantization-aware training (QAT) to masked convolutions & `CFG-Gate` + benchmarks identical architectures in **PyTorch** (Eager vs. `torch.compile` vs. INT8) and **TensorFlow** (Eager vs. `@tf.function`/XLA). | **Advanced** |

---

## 4. Architecture Diagram (WaveGuard-PixelFormer++)

```mermaid
flowchart TD
    X["Input Image (H x W x C)"] --> DWT["N1: Lossless Integer Lifting 2D DWT"]
    DWT --> LL["LL Subband (Global Structure)"]
    DWT --> HF["LH / HL / HH Subbands (Edges & Textures)"]
    X --> BORDER["N3: Observed-Only Border Encoder (BBMC, Zero Leakage)"]

    LL --> TF["N1 + N7: Linear-Cost Causal Transformer (O(N))"]
    TF --> SAL["N2: ANN Salience Scan Router (Hilbert / Diagonal)"]
    TF --> GATE["N4: Cross-Frequency Gate (CFG-Gate)"]
    BORDER --> GATE

    SAL --> PXL["N1 + N5: Orientation-Matched Gated PixelCNN (Checkerboard Parallel)"]
    HF --> PXL
    GATE --> PXL

    PXL --> EXIT["N6: Entropy-Guided Early-Exit Gate"]
    EXIT --> OUT["N10: INT8 QAT / Arithmetic Coder / Inverse DWT"]

    TF --> LOSS["N8: NLL + Edge-SSIM | N9: Manifold Consistency Loss"]
    PXL --> LOSS
```

---

## 5. Complete Gap Coverage Check

- **G1** (Raster bias / blind spots / top-half inpainting) → Solved by **N2 + N3**
- **G2** (Tiny codec lacks global semantics) → Solved by **N4 + N5**
- **G3** (Flat single-scale entanglement) → Solved by **N1 + N8**
- **G4** (Lossy VQ-VAE tokenizer in VAR) → Solved by **N1 + N5 + N8**
- **G5** (Uniform Transformer cost on all wavelets) → Solved by **N1**
- **G6** (Unstable random order / wasted background compute) → Solved by **N2 + N6**
- **G7** (LLM-scale latency & memory) → Solved by **N1 + N5 + N6 + N8 + N10**
- **G8** ($O(N^2)$ attention & hybrid fusion mismatch) → Solved by **N4 + N7**
- **G9** (Synthetic collapse / authentic-anchor problem) → Solved by **N9**
- **G10** (Edge/quantization hardware incompatibility) → Solved by **N10**

---

## 6. Two-Stage Publication Strategy
* **Stage 1 (Minimum Publishable Conference Paper — Core Tier):** Build & ablate **N1 + N2 + N4 + N5 + N8** against ANN, CNN, PixelCNN, Gated PixelCNN, and Small ViT on CIFAR-10 & MNIST.
* **Stage 2 (Journal / Extended Version — Full 10-Novelty System):** Layer in **N3 + N6 + N7 + N9 + N10** on higher-resolution **MedMNIST / Kodak** and include the full **PyTorch vs. TensorFlow/XLA + INT8 QAT** hardware efficiency study.
