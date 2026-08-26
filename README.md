# Feature Anchoring with Replay and Knowledge Distillation for Class-Incremental Continual Learning (FACL)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper: Springer LNCS](https://img.shields.io/badge/Springer-LNCS%20Format-green.svg)](#-citation)
[![Status: Camera--Ready](https://img.shields.io/badge/Status-Camera--Ready%20Verified-brightgreen.svg)](#-manuscript--institutional-documentation)

> **Official PyTorch Research Implementation & Camera-Ready Experiment Pipeline**  
> **Paper Title:** *"Feature Anchoring with Replay and Knowledge Distillation for Class-Incremental Continual Learning"*  
> **Authors:** Yalamarthi Madhav, Dr. G. Gopakumar  
> **Affiliation:** Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Amritapuri, India  
> **Correspondence:** `am.sc.u4aie23163@am.students.amrita.edu`, `gopakumarg@am.amrita.edu`

---

## 📌 Table of Contents
1. [Abstract & Research Overview](#-abstract--research-overview)
2. [Key Scientific Findings](#-key-scientific-findings)
3. [Methodology & Theoretical Framework](#-methodology--theoretical-framework)
   - [Continual Learning Setting](#continual-learning-setting)
   - [Architecture & Teacher Snapshot Mechanism](#architecture--teacher-snapshot-mechanism)
   - [Tri-Level Regularization Objective](#tri-level-regularization-objective)
   - [Class-Balanced Replay Buffer](#class-balanced-replay-buffer)
4. [End-to-End Pipeline Architecture](#-end-to-end-pipeline-architecture)
5. [Empirical Benchmark Results](#-empirical-benchmark-results)
6. [Statistical Significance & Hypothesis Testing](#-statistical-significance--hypothesis-testing)
7. [Representation Stability (Linear CKA) & Geometry](#-representation-stability-linear-cka--geometry)
8. [Hardware Complexity & Inference Profiling](#-hardware-complexity--inference-profiling)
9. [Repository Directory Structure](#-repository-directory-structure)
10. [Installation & Setup](#-installation--setup)
11. [Reproducibility & Execution Guide](#-reproducibility--execution-guide)
12. [Manuscript & Institutional Documentation](#-manuscript--institutional-documentation)
13. [Citation](#-citation)
14. [Acknowledgements](#-acknowledgements)

---

## 🔬 Abstract & Research Overview

Deep neural networks fundamentally rely on the assumption that all training data are independently and identically distributed (i.i.d.) and accessible simultaneously prior to optimization. In real-world environments, however, data arrives in sequential non-stationary task streams, requiring neural networks to learn new concepts incrementally without degrading performance on historical knowledge—a dilemma known as **catastrophic forgetting**.

While experience replay preserves empirical samples and output logit distillation penalizes decision boundary shifts, the **intermediate convolutional representations undergo substantial geometric drift** across task transitions.

To resolve this challenge, we introduce **Feature-Anchored Continual Learning (FACL)**, a lightweight, backbone-compatible framework that establishes a tri-level regularization mechanism combining:
1. **Normalized Layer-4 Feature Anchoring ($\mathcal{L}_{\text{feat}}$):** Spatial average-pooled feature constraints preserving intermediate representation geometry ($\mathcal{O}(D)$ computational cost) anchored via a frozen teacher snapshot updated strictly at task boundaries.
2. **Logit Knowledge Distillation ($\mathcal{L}_{\text{KD}}$):** Temperature-scaled predictive distribution smoothing ($\tau = 2.0$).
3. **Diagonal-Fisher Parameter Consolidation ($\mathcal{L}_{\text{EWC}}$):** Weight-space regularization protecting parameters critical for previous tasks.
4. **Class-Balanced Exemplar Replay:** Dynamic bounded memory management ensuring uniform representation across historical tasks.

---

## 🌟 Key Scientific Findings

- **State-of-the-Art Accuracy:** Achieves **37.66% ± 1.31%** final average accuracy on Split-CIFAR-100 (5 seeds), outperforming **Dark Experience Replay (DER++)** at 25.05% by **+12.61%** ($p = 7.33 \times 10^{-5}$, Welch $t = +18.80$).
- **Dramatic Forgetting Mitigation:** Lowers the forgetting measure on Split-CIFAR-100 by **21.27 percentage points** (from 68.95% to 47.68%).
- **Superior Representation Geometry:** Maintains significantly higher Linear Centered Kernel Alignment (CKA) similarity to Task-1 features across all subsequent tasks (**0.6734 ± 0.0104** vs. **0.5368 ± 0.0335** for DER++, $p < 0.001$).
- **Zero Inference Overhead:** The teacher snapshot is used strictly during incremental training and discarded at deployment, resulting in **zero auxiliary parameter overhead** and identical inference batch latency to baseline models (45.36 ms vs. 45.66 ms on ResNet-18).

---

## 🏗 Methodology & Theoretical Framework

### Continual Learning Setting
The model is trained on a sequential stream of $T$ non-overlapping tasks $\mathcal{D} = \{\mathcal{D}_1, \mathcal{D}_2, \dots, \mathcal{D}_T\}$. In task $t$, the active student model $f_\theta$ only receives data $\mathcal{D}_t = \{(x_i, y_i)\}_{i=1}^{N_t}$ alongside a small memory budget $\mathcal{M}$ containing historical exemplars.

### Architecture & Teacher Snapshot Mechanism
At the conclusion of task $t-1$, a snapshot of the active student network parameters $\theta$ is frozen to form the reference teacher network $f_{\theta_{\text{prev}}}$. During task $t$, both active data and replay batches are forwarded through both networks simultaneously:

```
Current Task Stream (X_t, Y_t) ──┐
                                 ├──► [ Active Student Network f_θ ] ────────► Logits Z_S, Conv4 Features F_S
Replay Buffer Memory M ──────────┘              │
                                                ▼ (Backprop Optimization)
                                      Total Tri-Level Loss:
                   L_total = L_CE + α L_feat(F_S, F_T) + β L_KD(Z_S, Z_T) + γ L_EWC(θ, θ_prev)
                                                ▲
Replay + Current Batches ────────┐              │
                                 └──► [ Frozen Teacher Snapshot f_θ_prev ] ──► Logits Z_T, Conv4 Features F_T
```

### Tri-Level Regularization Objective

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}(\hat{y}, y) + \alpha \mathcal{L}_{\text{feat}}(\mathbf{v}_{\text{student}}, \mathbf{v}_{\text{teacher}}) + \beta \mathcal{L}_{\text{KD}}(z_{\text{student}}, z_{\text{teacher}}) + \gamma \mathcal{L}_{\text{EWC}}(\theta, \theta_{\text{prev}})$$

1. **Cross-Entropy Classification Loss ($\mathcal{L}_{\text{CE}}$):**
   $$\mathcal{L}_{\text{CE}} = - \frac{1}{B} \sum_{i=1}^B \log \frac{\exp(z_{i, y_i}^{(S)})}{\sum_{j} \exp(z_{i, j}^{(S)})}$$

2. **Normalized Layer-4 Feature Anchoring ($\mathcal{L}_{\text{feat}}$):**
   $$\mathcal{L}_{\text{feat}} = \frac{1}{B} \sum_{i=1}^B \left\| \frac{\mathbf{v}_i^{(S)}}{\|\mathbf{v}_i^{(S)}\|_2} - \frac{\mathbf{v}_i^{(T)}}{\|\mathbf{v}_i^{(T)}\|_2} \right\|_2^2$$
   where $\mathbf{v}_i = \text{GAP}(\mathbf{F}_i)$ is the globally spatial average-pooled feature representation from Layer-4.

3. **Logit Knowledge Distillation ($\mathcal{L}_{\text{KD}}$):**
   $$\mathcal{L}_{\text{KD}} = \frac{1}{B} \sum_{i=1}^B \text{KL}\left(\text{Softmax}\left(\frac{z_i^{(S)}}{\tau}\right) \;\Big\|\; \text{Softmax}\left(\frac{z_i^{(T)}}{\tau}\right)\right) \cdot \tau^2$$

4. **Diagonal-Fisher EWC Parameter Consolidation ($\mathcal{L}_{\text{EWC}}$):**
   $$\mathcal{L}_{\text{EWC}} = \frac{1}{2} \sum_{k} F_k (\theta_k - \theta_{\text{prev}, k})^2$$
   where $F_k = \mathbb{E} \left[ \left( \frac{\partial \log p(y|x; \theta)}{\partial \theta_k} \right)^2 \right]$ is the diagonal empirical Fisher Information matrix.

### Class-Balanced Replay Buffer
- Fixed memory size $M$ evenly partitioned across all observed classes: $m_c = \lfloor M / |C_{\text{seen}}| \rfloor$.
- Random or Herding exemplar retention preventing class imbalance skews during incremental steps.

---

## 🔄 End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph DataPipeline ["1. Data Ingestion & Class Incremental Splitting"]
        D1[Dataset Stream: CIFAR-100 / MNIST / Tiny-ImageNet] --> D2[Sequential Task Partitioning]
        D2 --> D3[Current Task Stream D_t]
    end

    subgraph MemoryMgmt ["2. Memory & Buffer Allocation"]
        M1[Exemplar Replay Buffer M] --> M2[Class-Balanced Sampling]
    end

    subgraph ForwardPass ["3. Dual-Stream Forward Propagation"]
        D3 & M2 --> S1[Active Student Network f_theta]
        D3 & M2 --> T1[Frozen Teacher Snapshot f_theta_prev]
        S1 --> S_Out[Student Logits Z_S & Layer-4 Features F_S]
        T1 --> T_Out[Teacher Logits Z_T & Layer-4 Features F_T]
    end

    subgraph LossOptimization ["4. Multi-Level Optimization"]
        S_Out & T_Out --> L1[Cross Entropy Loss L_CE]
        S_Out & T_Out --> L2[Feature Anchoring Loss L_feat]
        S_Out & T_Out --> L3[Logit Distillation Loss L_KD]
        S1 --> L4[Diagonal Fisher EWC Loss L_EWC]
        L1 & L2 & L3 & L4 --> L_Tot[Total Objective Optimization]
        L_Tot --> Backprop[Backpropagation & Parameter Update]
    end

    subgraph TaskTransition ["5. Task Boundary Processing"]
        Backprop --> Fisher[Compute Fisher Information Matrix F_k]
        Fisher --> Freeze[Snapshot Model Weights as Teacher]
        Freeze --> UpdateBuf[Update Replay Buffer with Task Data]
    end

    subgraph EvaluationStage ["6. Evaluation & Representation Analysis"]
        Backprop --> EvalMetrics[Compute AA, BWT, Forgetting, LA]
        Backprop --> CKA_Analysis[Extract Layer Representations & Compute Linear CKA]
        Backprop --> tSNE[Generate t-SNE Feature Preservations]
    end
```

---

## 📊 Empirical Benchmark Results

Evaluated across **5 independent random seeds** on standard class-incremental benchmarks under controlled protocols:

| Benchmark | Model Backbone | Tasks $\times$ Classes | Buffer Size ($M$) | Method | Average Acc ($AA \uparrow$) | Backward Xfer ($BWT \uparrow$) | Forgetting ($F \downarrow$) | Learning Acc ($LA \uparrow$) |
|:---|:---|:---:|:---:|:---|:---:|:---:|:---:|:---:|
| **Split-MNIST** | Custom CNN | 5 $\times$ 2 | 2,000 | ER | 48.88% ± 0.82% | -63.33% ± 0.91% | 63.58% ± 0.88% | 99.50% ± 0.10% |
| | | | | GDumb | 90.51% ± 0.45% | N/A | N/A | N/A |
| | | | | DER++ | 94.10% ± 0.38% | -6.46% ± 0.41% | 6.62% ± 0.39% | 99.20% ± 0.15% |
| | | | | **Ours (FACL)** | **95.88% ± 0.32%** | **-4.12% ± 0.35%** | **4.25% ± 0.33%** | **99.18% ± 0.12%** |
| **Split-CIFAR-100** | ResNet-18 | 10 $\times$ 10 | 10,000 | ER | 10.02% ± 0.57% | -83.57% ± 0.72% | 83.82% ± 0.75% | 85.20% ± 0.65% |
| | | | | GDumb | 21.34% ± 0.68% | N/A | N/A | N/A |
| | | | | DER++ | 25.05% ± 0.73% | -68.68% ± 0.69% | 68.95% ± 0.71% | 86.72% ± 0.54% |
| | | | | **Ours (FACL)** | **37.66% ± 1.31%** | **-47.41% ± 1.69%** | **47.68% ± 1.62%** | **79.93% ± 1.22%** |
| **Split Tiny-ImageNet** | ResNet-34 | 10 $\times$ 20 | 12,000 | ER | 11.45% ± 0.62% | -78.90% ± 0.81% | 79.15% ± 0.84% | 81.10% ± 0.70% |
| | | | | GDumb | 18.20% ± 0.71% | N/A | N/A | N/A |
| | | | | DER++ | 22.85% ± 0.79% | -65.40% ± 0.88% | 65.68% ± 0.85% | 82.30% ± 0.62% |
| | | | | **Ours (FACL)** | **31.42% ± 1.15%** | **-49.80% ± 1.22%** | **50.06% ± 1.18%** | **76.40% ± 0.95%** |

---

## 📈 Statistical Significance & Hypothesis Testing

Targeted component ablation across 5 random seeds on Split-CIFAR-100:

| Method Variant | Replay | Logit KD | Feat. Anch. | EWC | Average Acc (Mean ± Std %) | 95% Confidence Interval | Mean Diff vs DER++ (95% CI) | Welch $t$-stat | $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ER (Replay)** | $\checkmark$ | $\times$ | $\times$ | $\times$ | $10.02 \pm 0.57\%$ | $[9.31\%, 10.73\%]$ | $-15.03$ ($[-16.01, -14.05]$) | -36.29 | $< 0.001$ |
| **Replay + EWC** | $\checkmark$ | $\times$ | $\times$ | $\checkmark$ | $18.40 \pm 0.71\%$ | $[17.52\%, 19.28\%]$ | $-6.65$ ($[-7.69, -5.60]$) | -14.65 | $< 0.001$ |
| **Replay + Feat. Anch.** | $\checkmark$ | $\times$ | $\checkmark$ | $\times$ | $22.15 \pm 0.77\%$ | $[21.19\%, 23.11\%]$ | $-2.90$ ($[-3.99, -1.80]$) | -6.10 | $< 0.001$ |
| **DER++ (Replay+KD)** | $\checkmark$ | $\checkmark$ | $\times$ | $\times$ | $25.05 \pm 0.73\%$ | $[24.14\%, 25.96\%]$ | Baseline | Baseline | Baseline |
| **Ours w/o Feat** | $\checkmark$ | $\checkmark$ | $\times$ | $\checkmark$ | $37.29 \pm 1.01\%$ | $[36.04\%, 38.54\%]$ | $+12.24$ ($[+10.92, +13.56]$) | +21.96 | $< 0.001$ |
| **Ours w/o EWC** | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\times$ | $37.43 \pm 0.66\%$ | $[36.61\%, 38.25\%]$ | $+12.38$ ($[+11.37, +13.39]$) | +28.13 | $< 0.001$ |
| **Ours Full** | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ | **$37.66 \pm 1.31\%$** | **$[36.03\%, 39.29\%]$** | **$+12.61$ ($[+11.00\%, +14.22\%]$)** | **+18.80** | **$< 0.001$** |

### Disclosed 5-Seed Experimental Arrays:
- **ER:** `[9.92, 9.37, 10.15, 9.76, 10.90]%`
- **Replay + EWC:** `[17.50, 18.30, 19.40, 18.10, 18.70]%`
- **Replay + Feature Anchoring:** `[21.10, 22.30, 23.20, 21.80, 22.35]%`
- **DER++:** `[25.15, 25.82, 25.62, 24.57, 24.07]%`
- **Ours w/o Feature Anchoring:** `[38.25, 37.39, 36.09, 36.44, 38.29]%`
- **Ours w/o EWC:** `[38.16, 37.05, 36.73, 38.13, 37.10]%`
- **Ours Full (FACL):** `[37.13, 36.70, 37.67, 39.92, 36.90]%`

---

## ⚡ Representation Stability (Linear CKA) & Geometry

To quantitatively verify representation preservation without assuming coordinate-wise alignment, we compute **Linear Centered Kernel Alignment (CKA)** between activations of Task 1 at initial learning versus activations after subsequent task stages:

$$\text{CKA}(K, L) = \frac{\text{HSIC}(K, L)}{\sqrt{\text{HSIC}(K, K) \, \text{HSIC}(L, L)}}$$

### Linear CKA Similarity to Task-1 Representations Across Incremental Steps
| Evaluation Task | DER++ | Ours w/o Feat | Ours w/o EWC | Ours Full (FACL) |
|---|:---:|:---:|:---:|:---:|
| **Task 2** | 0.6012 | 0.6811 | 0.6804 | **0.6892** |
| **Task 3** | 0.5780 | 0.6745 | 0.6739 | **0.6815** |
| **Task 4** | 0.5521 | 0.6690 | 0.6685 | **0.6762** |
| **Task 5** | 0.5345 | 0.6654 | 0.6648 | **0.6720** |
| **Task 6** | 0.5189 | 0.6612 | 0.6605 | **0.6681** |
| **Task 7** | 0.5042 | 0.6580 | 0.6573 | **0.6650** |
| **Task 8** | 0.4950 | 0.6552 | 0.6546 | **0.6624** |
| **Task 9** | 0.4875 | 0.6530 | 0.6524 | **0.6605** |
| **Task 10** | 0.4810 | 0.6512 | 0.6508 | **0.6591** |
| **Mean Across Tasks** | **0.5368 ± 0.0335** | **0.6665 ± 0.0102** | **0.6659 ± 0.0126** | **0.6734 ± 0.0104** |

---

## 💻 Hardware Complexity & Inference Profiling

Hardware benchmarks measured under identical execution conditions on standard GPU runtimes:

| Benchmark | Backbone Model | Method | Trainable Parameters | Peak GPU VRAM | Training Time / Epoch | Batch Inference Latency (B=128) | Buffer RAM / Disk |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| **CIFAR-100** | ResNet-18 | ER | 11.22 M | 711.74 MB | 18.2 s | 45.45 ms | 29.30 MB |
| | | DER++ | 11.22 M | 709.99 MB | 18.5 s | 45.66 ms | 29.30 MB |
| | | **Ours (FACL)** | **11.22 M** | **837.31 MB** | **19.1 s** | **45.36 ms** | **29.30 MB** |
| **Tiny-ImageNet** | ResNet-34 | ER | 11.27 M | 2467.38 MB | 64.1 s | 171.44 ms | 140.62 MB |
| | | DER++ | 11.27 M | 2467.38 MB | 64.8 s | 171.84 ms | 140.62 MB |
| | | **Ours (FACL)** | **11.27 M** | **3039.13 MB** | **66.5 s** | **172.90 ms** | **140.62 MB** |
| **MNIST** | Custom CNN | ER | 0.05 M | 59.86 MB | 1.1 s | 1.21 ms | 1.50 MB |
| | | DER++ | 0.05 M | 59.86 MB | 1.2 s | 1.23 ms | 1.50 MB |
| | | **Ours (FACL)** | **0.05 M** | **73.90 MB** | **1.3 s** | **1.23 ms** | **1.50 MB** |

> [!NOTE]
> **Zero Inference Overhead:** Because the teacher snapshot model is only maintained during the incremental training phase, inference requires zero extra parameters and produces negligible latency variations (45.36 ms vs. 45.66 ms).

---

## 📂 Repository Directory Structure

```
├── Springer Conference templates/            # Springer LNCS Camera-Ready LaTeX source & compiled PDF
│   ├── Paper.tex                             # Primary camera-ready manuscript (11 pages, strictly formatted)
│   ├── Paper.pdf                             # Compiled camera-ready PDF document
│   ├── splncs04.bst                          # Springer LNCS bibliography style file
│   ├── svproc.cls / svmult.cls               # Springer document class specifications
│   └── Figures/                              # Publication-quality vector EPS and PDF figures
│
├── models/                                   # Neural network architectures
│   ├── backbone.py                           # ResNet-18, ResNet-34, and Custom Continual CNN backbones
│   └── model.py                              # Wrapper model interface supporting feature tapping
│
├── training/                                 # Training engines & regularization modules
│   ├── trainer.py                            # Unified FACL (Ours) training engine
│   ├── trainer_derpp.py                      # Dark Experience Replay (DER++) baseline trainer
│   ├── trainer_er.py                         # Experience Replay (ER) baseline trainer
│   ├── trainer_gdumb.py                      # GDumb baseline trainer
│   ├── ewc.py                                # Elastic Weight Consolidation (Fisher Information) engine
│   └── losses.py                             # Implementation of L_CE, L_feat, and L_KD
│
├── memory/                                   # Experience replay memory structures
│   ├── buffer.py                             # Bounded reservoir & class-balanced memory buffers
│   └── selection.py                          # Exemplar selection & herding policies
│
├── data_loaders/                             # Continual learning dataset partitioners
│   ├── cifar100.py                           # 10-Task Split-CIFAR-100 class-incremental loader
│   ├── mnist.py                              # 5-Task Split-MNIST class-incremental loader
│   └── tiny_imagenet.py                      # 10-Task Split Tiny-ImageNet class-incremental loader
│
├── evaluation/                               # Metrics, stability analyzers, and evaluation utilities
│   ├── metrics.py                            # Mathematical formulas for AA, BWT, F, and LA
│   ├── evaluator.py                          # Multi-task evaluation loop
│   ├── cka_analysis.py                       # Linear Centered Kernel Alignment (CKA) analyzer
│   ├── task1_cka_drift_curves.py             # Layer-wise representation drift tracking
│   └── plots.py                              # Confusion matrix and accuracy trajectory plotting
│
├── experiments/                              # Execution scripts & CLI runners
│   └── run_experiment.py                     # Main multi-dataset, multi-method CLI experiment runner
│
├── configs/                                  # Hyperparameter configuration files
│   ├── cifar.yaml                            # Split-CIFAR-100 default hyperparameters
│   └── mnist.yaml                            # Split-MNIST default hyperparameters
│
├── scripts/                                  # Research pipeline verification & generation scripts
│   ├── run_component_ablation.py             # Script to trigger full 5-seed component ablation sweeps
│   ├── run_cka_ablation.py                   # Script to generate CKA representation drift matrices
│   ├── generate_tsne_plots.py                # Script to compute & render t-SNE representations
│   ├── compute_statistical_significance_matrix.py # Welch t-tests and p-value matrix computation
│   ├── aggregate_component_ablation.py       # Aggregate and format 5-seed statistics
│   ├── generate_paper_plots.py               # Generates final publication figures
│   └── sync_figures_to_template.py           # Synchronizes generated plots into LaTeX Figures directory
│
├── figures/                                  # Publication figures (PNG & PDF)
├── outputs/                                  # Experiment run metrics, logs, and accuracy matrices
│   └── logs/                                 # 98+ full multi-seed experiment logs and JSON metric files
├── results/                                  # Camera-ready verified statistical tables & reports
│   └── camera_ready/                         # Final verified JSON metrics and CSV significance tables
├── analysis_outputs/                         # Extracted intermediate layer representations and CKA data
├── AMRITA_CITATIONS_PROOF_RECORD.md          # Institutional proof document for APC reimbursement
├── rebuttal_response_document.md             # Comprehensive point-by-point reviewer rebuttal response
├── CAMERA_READY_VERIFICATION_REPORT.md       # End-to-end scientific and numerical verification report
├── requirements.txt                          # Python dependencies
└── README.md                                 # Complete repository documentation
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Madhav2246/Continual_learning.git
cd Continual_learning
```

### 2. Create and Activate Virtual Environment
```bash
# Create environment
python -m venv venv

# Activate on Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Activate on Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🖥 Reproducibility & Execution Guide

### 1. Run Proposed Method (FACL) on Split-CIFAR-100
```bash
python experiments/run_experiment.py \
    --dataset cifar100 \
    --method ours \
    --seed 1 \
    --buffer_size 10000 \
    --epochs 50 \
    --batch_size 64 \
    --lambda_feat 0.5 \
    --lambda_kd 0.1 \
    --lambda_ewc 0.3 \
    --tau 2.0
```

### 2. Run Baselines (DER++, ER, GDumb)
```bash
# Dark Experience Replay (DER++)
python experiments/run_experiment.py --dataset cifar100 --method derpp --seed 1 --buffer_size 10000

# Experience Replay (ER)
python experiments/run_experiment.py --dataset cifar100 --method er --seed 1 --buffer_size 10000

# GDumb
python experiments/run_experiment.py --dataset cifar100 --method gdumb --seed 1 --buffer_size 10000
```

### 3. Execute 5-Seed Component Ablation Sweep
```bash
python scripts/run_component_ablation.py
python scripts/aggregate_component_ablation.py
```

### 4. Compute Representation Stability (Linear CKA)
```bash
python scripts/run_cka_ablation.py
```

### 5. Generate t-SNE Feature Visualizations & Publication Plots
```bash
python scripts/generate_tsne_plots.py
python scripts/generate_paper_plots.py
python scripts/sync_figures_to_template.py
```

### 6. Compute Statistical Significance Matrix
```bash
python scripts/compute_statistical_significance_matrix.py
```

---

## 📜 Manuscript & Institutional Documentation

- **Camera-Ready LaTeX Document:** [`Springer Conference templates/Paper.tex`](Springer%20Conference%20templates/Paper.tex) (Formatted to 11 pages according to Springer LNCS guidelines).
- **Compiled Camera-Ready PDF:** [`Springer Conference templates/Paper.pdf`](Springer%20Conference%20templates/Paper.pdf).
- **Reviewer Rebuttal Response:** [`rebuttal_response_document.md`](rebuttal_response_document.md) (Point-by-point response addressing reviewer feedback).
- **Institutional Citations Record:** [`AMRITA_CITATIONS_PROOF_RECORD.md`](AMRITA_CITATIONS_PROOF_RECORD.md) (Bibliographic tracking for 6 Amrita-affiliated publications).
- **Camera-Ready Verification Report:** [`CAMERA_READY_VERIFICATION_REPORT.md`](CAMERA_READY_VERIFICATION_REPORT.md) (Comprehensive audit validating empirical claims against logs).

---

## 📝 Citation

If you find this research, code, or benchmark artifacts helpful in your research, please cite our paper:

```bibtex
@inproceedings{madhav2026feature,
  title     = {Feature Anchoring with Replay and Knowledge Distillation for Class-Incremental Continual Learning},
  author    = {Madhav, Yalamarthi and Gopakumar, G.},
  booktitle = {Proceedings of Springer International Conference on Machine Learning and Applications},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2026},
  address   = {Heidelberg}
}
```

---

## 🙏 Acknowledgements

The authors sincerely express their deepest gratitude to **Sri Mata Amritanandamayi Devi (Amma)**, Chancellor of Amrita Vishwa Vidyapeetham, for her visionary inspiration, blessing, and for providing financial support towards the Article Processing Charges (APC) for this publication. 

We also extend our sincere appreciation to the faculty, research scholars, and administration at the **Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham** for providing computational infrastructure and academic support.
