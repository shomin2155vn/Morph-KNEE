# MorphKnee — Curriculum Prior-Guided Self-Supervised Learning for 3D Knee MRI

**MorphKnee** is a self-supervised Masked Image Modeling (MIM) and downstream transfer benchmarking framework for 3D knee MRI osteoarthritis assessment (5-class Kellgren–Lawrence grading, KL 0–4) using a **3D DenseNet-121** backbone.

This repository packages the **unified downstream full fine-tuning notebook**, **fine-tuning training logs**, and **verified test evaluation outputs** across four initialization branches under a shared, reproducible protocol.

---

## Motivation & Method Overview

- **Downstream Insight:** In 3D knee MRI for osteoarthritis grading, key diagnostic cues are highly localized around the joint region, whereas uniform random masking spends substantial reconstruction capacity on homogeneous regions.
- **Proposed Strategy (MorphKnee):** Replaces uniform random masking (**SparK**) and dual EMA teacher–student masking (**AnatoMask**) with an **image-derived anatomical prior map** paired with a **curriculum masking schedule**.
- **Efficiency & Reproducibility:** Eliminates the compute and memory overhead of maintaining a separate EMA teacher encoder–decoder during pretraining, while enforcing identical encoder–decoder architecture, data splits, mixed-precision (`bfloat16`) training, SHA-256 checkpoint/data provenance, and dual-best validation checkpointing (`val_accuracy` & `val_macro_f1`).

---

## Benchmark Results (5-Class KL Grading, Full Fine-Tuning)

All four branches share the exact same **3D DenseNet-121** encoder (11.24M parameters), preprocessing (`120×160×160` native → `128×160×160` symmetric zero-padded after whole-volume z-score), training splits (`5,698 train / 815 val / 1,636 test` from OAI sagittal DESS MRI), and optimizer settings evaluated consistently across matched training seeds.

### 1. Accuracy-Selected Checkpoints (`val_accuracy`, Mean ± SD across training seeds, $N = 1{,}636$)

| Initialization Method | Pretraining Regime | Accuracy (%) | Macro-F1 (%) | Macro OvR AUC (%) | Δ Acc vs. MorphKnee | Δ Macro-F1 vs. MorphKnee |
|---|---|---:|---:|---:|---:|---:|
| **MorphKnee (Proposed)** | Curriculum anatomical-prior MIM (no teacher) | **66.95 ± 0.65** | **62.38 ± 1.11** | **89.94 ± 0.40** | — | — |
| **SparK (Baseline)** | Uniform random masking MIM | 65.99 ± 0.42 | 62.34 ± 1.59 | 89.84 ± 0.12 | **+0.96%** | **+0.04%** |
| **AnatoMask** | EMA teacher-guided MIM | 65.57 ± 0.55 | 57.88 ± 0.79 | 89.69 ± 0.18 | **+1.38%** | **+4.50%** |
| **ImageNet Init** | Supervised 2D→3D inflated pretraining | 65.46 ± 0.43 | 61.26 ± 0.77 | 87.90 ± 0.38 | **+1.49%** | **+1.12%** |

### 2. Macro-F1-Selected Checkpoints (`val_macro_f1`, Mean ± SD across training seeds, $N = 1{,}636$)

| Initialization Method | Accuracy (%) | Macro-F1 (%) | Macro OvR AUC (%) |
|---|---:|---:|---:|
| **MorphKnee (Proposed)** | 64.53 ± 1.33 | **64.35 ± 1.36** | 89.71 ± 0.17 |
| **SparK (Baseline)** | 66.20 ± 0.63 | 64.28 ± 1.72 | 89.68 ± 0.12 |
| **AnatoMask** | 66.08 ± 0.95 | 63.77 ± 2.12 | **90.01 ± 0.27** |
| **ImageNet Init** | 64.53 ± 0.50 | 62.18 ± 1.64 | 88.03 ± 0.64 |

> Detailed summary and per-run metrics are provided in [`results/benchmark_summary.csv`](results/benchmark_summary.csv) and [`results/benchmark_by_seed.csv`](results/benchmark_by_seed.csv).

### Mean Test Confusion Matrix (MorphKnee, Accuracy-Selected)

![MorphKnee Mean Confusion Matrix](assets/morphknee_confusion_matrix.png)

---

## Repository Structure

```text
MorphKnee-Benchmark/
├── README.md
├── requirements.txt
├── notebooks/
│   └── DenseNet121_KL_Full_Finetuning_Unified.ipynb   # Unified multi-branch fine-tuning & evaluation notebook
├── results/
│   ├── benchmark_summary.csv                          # Aggregated Mean ± SD across all 4 branches
│   └── benchmark_by_seed.csv                          # Per-run test metrics
├── assets/
│   └── morphknee_confusion_matrix.png                 # Mean count & row-normalized confusion matrix
└── checkpoints/
    ├── morphknee_proposed/                            # Training histories & full test evaluation outputs
    ├── spark/
    ├── anatomask/
    └── imagenet/
```

Each run directory under `checkpoints/<branch>/` contains:
- `metrics.csv`: Per-epoch training and validation history.
- `test_accuracy/` & `test_macro_f1/`: Full test evaluation artifacts (`test_metrics.json`, `test_classification_report.csv`, `test_confusion_matrix.csv`, `test_predictions.csv`).

*Note: Binary PyTorch weight files (`*.pt`) and raw OAI MRI scans are excluded from this repository to keep it lightweight and comply with OAI data-use agreements.*

---

## Reproducing Fine-Tuning / Evaluation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open [`notebooks/DenseNet121_KL_Full_Finetuning_Unified.ipynb`](notebooks/DenseNet121_KL_Full_Finetuning_Unified.ipynb) (tested on Google Colab A100/L4 with PyTorch 2.x and `bfloat16` AMP).
3. Configure `BRANCHES` (`['proposed_ssl', 'spark_ssl', 'anatomask_student', 'imagenet']`), `SEEDS`, and dataset/checkpoint paths in **Stage 1**.
