# Mini-ResNet from Scratch (PyTorch)

**English** | [简体中文](README_zh.md)

From-scratch PyTorch implementation of a Residual Network (`ResBlock` + configurable-depth `MiniResNet`) on Fashion-MNIST, built to verify the **degradation problem** and the role of skip connections through controlled depth ablations.

## Architecture & Experimental Protocol
- **Core Modules**: `ResBlock` (two `3×3` Conv-BN layers + identity / `1×1` projection shortcut) and 3-stage `MiniResNet` (`16 → 32 → 64` channels, `AdaptiveAvgPool2d`, linear classifier).
- **Zero-Leakage Split**: `8,000` train / `2,000` validation disjoint subsets sampled strictly from the official Fashion-MNIST training split; full `10,000` official test split kept locked until final evaluation with the best validation-loss checkpoint (`copy.deepcopy`).
- **Training Setup**: `AdamW (lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR (T_max=8, eta_min=1e-5)`, `batch_size=128`, `epochs=8`, fixed `seed=42`, trained on Apple Silicon (`mps`).

## Depth & Residual Ablation Results

| Model | Depth | Residual | Final Train Loss | Best Val Loss | Test Loss | Test Acc (10k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `blocks=2`, Plain | 14-layer | No | 0.1774 | 0.3607 | 0.3448 | 87.82% |
| `blocks=2`, ResNet | 14-layer | Yes | 0.1791 | 0.3541 | 0.3637 | 87.12% |
| `blocks=5`, Plain | 32-layer | No | **0.3035** | 0.4025 | 0.4066 | **85.73%** |
| `blocks=5`, ResNet | 32-layer | Yes | **0.1308** | **0.3372** | **0.3365** | **88.24%** |

![Training Loss and Validation Accuracy Curves](results_curves.png)

## Key Takeaway
- At **14 layers**, `BatchNorm2d` alone keeps the plain CNN trainable and competitive with ResNet.
- At **32 layers**, the plain CNN suffers from classic **optimization degradation** (both training loss worsens from `0.1774 → 0.3035` and test accuracy drops from `87.82% → 85.73%`), whereas residual skip connections recover gradient flow and improve both optimization (`0.1308`) and generalization (**`88.24%`**, `+2.51%` over 32-layer plain).

## Quick Start
```bash
pip install -r requirements.txt
python mini_resnet.py
```

## Note
All core model modules (`ResBlock`, `MiniResNet`) and training/evaluation loops were written by hand in PyTorch under AI guidance as a self-study exercise. AI tools assisted with the plotting script and README documentation.
