# Efficient Sparse Model Ensemble via Lightweight Input-Aware Gating

> Minseo Kim, CSE, POSTECH (20220834)  
> Advisor: Prof. Suha Kwak  
> POSTECH CSE 과제연구 2025 Spring

## Overview

A single SOTA model does not always perform best for every input. This work proposes a **two-stage gating-based sparse ensemble** framework that dynamically selects a small subset of expert models per input using lightweight features, achieving both efficiency and strong generalization.

### Key Contributions

1. **Input-Aware Expert Selection** — Learns input-specific model preferences using a lightweight 1-layer Vision Transformer as the feature extractor.
2. **Efficient Sparse Inference** — Routes only a top-k subset of experts, reducing inference cost compared to full-model ensemble.
3. **Robust Generalization** — Outperforms prior Tuning Ensemble by **+13.3%** on Out-of-Distribution (OOD) benchmarks (ImageNet-A/R/SK/V2).

## Method

The framework consists of two training stages:

### Stage 1: Gating Module 1 (Logit-based Soft Label Generation)
- Takes pre-computed logits from all models in the model pool as input.
- Trains an MLP-based gating network to produce soft model weights via cross-entropy loss.
- The resulting gate weights are saved as **soft labels** for Stage 2.
- Implementation: [`trainers/tune_en.py`](trainers/tune_en.py)

### Stage 2: Gating Module 2 (Feature-based Weight Prediction)
- Trains a lightweight MLP gating module using 1-layer ViT features as input.
- Learns to predict the soft labels from Stage 1 via **KL Divergence loss**.
- At inference, only the top-k models selected by this gating module are executed.
- Implementation: [`trainers/stage2_train_eval.py`](trainers/stage2_train_eval.py)

### Inference
- Only Gating Module 2 is needed at inference time (no full model forwarding).
- Top-k expert models are selected and their logits are ensemble-weighted.

## Model Pool

Experiments use the following Vision-Language models:
- CLIP-ViT-B/16, CLIP-ViT-B/32, CLIP-ViT-L/14, SigLIP-B/16

## Results

### Domain Generalization (ImageNet → OOD)

| Method | ImageNet | IN-A | IN-R | IN-SK | IN-V2 | OOD-Avg |
|---|---|---|---|---|---|---|
| Best Single Model | 76.7 | 69.3 | 89.3 | 66.6 | 68.4 | 73.4 |
| Avg Ensemble | 77.5 | 64.1 | 89.7 | 66.0 | 71.0 | 72.7 |
| Tuning Ensemble | 74.4 | 58.0 | 76.4 | 58.5 | 68.1 | 65.3 |
| **Ours (All model)** | **78.8** | 62.0 | **91.3** | 68.0 | **71.8** | 73.3 |
| **Ours (Top-2)** | 78.7 | **66.3** | 91.0 | **67.8** | 70.9 | **74.0** |

## Repository Structure

```
├── train.py                          # Main entry point (Stage 1 training)
├── precompute.py                     # Pre-compute model logits
├── extract_lightweight_features.py   # Extract 1-layer ViT features (Stage 2 input)
├── feature_extractor.py              # Feature extractor module
├── evaluate_end_to_end.py            # End-to-end evaluation
├── imagenet_classnames.py            # ImageNet class names
├── trainers/
│   ├── stage2_train_eval.py          # [OUR METHOD] Stage 2 gating module training & eval
│   ├── tune_en.py                    # [OUR METHOD] Stage 1 soft label generation
│   ├── utils_2.py                    # OneLayerViT, SparseWeightGenerator utilities
│   ├── evaluator.py                  # Evaluation utilities
│   ├── trainingfree_en.py            # Training-free ensemble baseline
│   ├── zs_en.py                      # Zero-shot ensemble
│   ├── baseline_en.py                # Baseline ensemble
│   └── train_stage2.sh               # Stage 2 training run script
├── configs/                          # Dataset and trainer configs
├── datasets/                         # Dataset loaders
├── scripts/                          # Training/evaluation shell scripts
├── clip/                             # CLIP model utilities
└── docs/                             # Documentation and figures
```

## Installation

Please follow [docs/INSTALL.md](docs/INSTALL.md) for installation instructions.

## Data Preparation

Please follow [docs/DATASETS.md](docs/DATASETS.md) to prepare all datasets.

## Running Experiments

### Step 1: Pre-compute model logits (Stage 1 data)
```bash
bash code_precompute.sh
```

### Step 2: Train Stage 1 Gating Module (soft label generation)
```bash
python train.py --trainer TuneEn --dataset imagenet ...
```
See [`scripts/tune_en/`](scripts/tune_en/) for full scripts.

### Step 3: Extract lightweight features
```bash
python extract_lightweight_features.py ...
```

### Step 4: Train Stage 2 Gating Module & Evaluate
```bash
bash trainers/train_stage2.sh
```

## Acknowledgements

This codebase builds upon [Beyond Sole Strength (Lu et al., ICML 2024)](https://arxiv.org/pdf/2311.17091.pdf), [PromptSRC](https://github.com/muzairkhattak/PromptSRC), [MaPLe](https://github.com/muzairkhattak/multimodal-prompt-learning), and [CoCoOp/CoOp](https://github.com/KaiyangZhou/CoOp).

<!-- ## Citation

```bibtex
@misc{kim2025efficient,
  title={Efficient Sparse Model Ensemble via Lightweight Input-Aware Gating},
  author={Minseo Kim},
  year={2025},
  institution={POSTECH CSE}
}
``` -->
