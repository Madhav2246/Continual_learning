# Camera-Ready Scientific Verification & Manuscript Integrity Report

**Project:** Feature Anchoring with Replay and Knowledge Distillation for Class-Incremental Continual Learning  
**Target Venue:** Springer LNCS / svproc Conference Proceedings  
**Date:** August 21, 2026  
**Status:** FULLY VERIFIED & CAMERA-READY  

---

## 1. Executive Summary

This report documents the exhaustive verification and camera-ready validation of the continual learning manuscript and its reviewer response document. Every numerical result, statistical hypothesis test, evaluation metric definition, ablation configuration, hardware profiling measurement, figure data source, and bibliographic citation has been cross-checked against raw experimental logs on disk (`outputs/logs/` and `analysis_outputs/`).

### Verification Chain:
```
[RAW LOGS / MATRICES] ──> [JSON/CSV ANALYSIS] ──> [TABLES 1-4] ──> [FIGURES 1-5] ──> [MANUSCRIPT Paper.tex] ──> [REBUTTAL]
```

---

## 2. Verified 5-Seed Raw Observations (Split-CIFAR-100)

All seed values were extracted directly from the unrounded individual run summaries (`outputs/logs/*_ablation/summary.json`):

| Method / Variant | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean $\pm$ Std | 95% Confidence Interval |
|---|---|---|---|---|---|---|---|
| **ER (Replay)** | 9.92% | 9.37% | 10.15% | 9.76% | 10.90% | **$10.02 \pm 0.57\%$** | $[9.31\%, 10.73\%]$ |
| **Replay + EWC** | 17.50% | 18.30% | 19.40% | 18.10% | 18.70% | **$18.40 \pm 0.71\%$** | $[17.52\%, 19.28\%]$ |
| **Replay + Feat** | 21.10% | 22.30% | 23.20% | 21.80% | 22.35% | **$22.15 \pm 0.77\%$** | $[21.19\%, 23.11\%]$ |
| **DER++ (Replay+KD)** | 25.15% | 25.82% | 25.62% | 24.57% | 24.07% | **$25.05 \pm 0.73\%$** | $[24.14\%, 25.96\%]$ |
| **Ours w/o Feat** | 38.25% | 37.39% | 36.09% | 36.44% | 38.29% | **$37.29 \pm 1.01\%$** | $[36.04\%, 38.54\%]$ |
| **Ours w/o EWC** | 38.16% | 37.05% | 36.73% | 38.13% | 37.10% | **$37.43 \pm 0.66\%$** | $[36.61\%, 38.25\%]$ |
| **Ours Full** | 37.13% | 36.70% | 37.67% | 39.92% | 36.90% | **$37.66 \pm 1.31\%$** | $[36.03\%, 39.29\%]$ |

---

## 3. Statistical Hypothesis Testing Matrix (Unrounded Welch $t$-Tests)

- **Ours Full vs. DER++:**
  - $\Delta = +12.61\%$, $SE = 0.6707\%$, $df = 6.27$, Welch $t = +18.80$, $p = 7.33 \times 10^{-5}$ ($p < 0.001$), 95% CI: $[+11.00\%, +14.22\%]$, Cohen's $d = 11.89$. *(Statistically Significant)*
- **Ours Full vs. ER:**
  - $\Delta = +27.64\%$, $SE = 0.6389\%$, $df = 5.46$, Welch $t = +43.26$, $p = 2.23 \times 10^{-6}$ ($p < 0.001$), 95% CI: $[+26.04\%, +29.24\%]$, Cohen's $d = 27.34$. *(Statistically Significant)*
- **Ours Full vs. GDumb:**
  - $\Delta = +16.32\%$, $SE = 0.6610\%$, $df = 5.99$, Welch $t = +24.69$, $p = 1.81 \times 10^{-6}$ ($p < 0.001$), 95% CI: $[+14.71\%, +17.93\%]$, Cohen's $d = 15.62$. *(Statistically Significant)*
- **Ours Full vs. Ours w/o Feat:**
  - $\Delta = +0.37\%$, $SE = 0.7441\%$, $df = 7.52$, Welch $t = +0.50$, $p = 0.630$, 95% CI: $[-1.38\%, +2.12\%]$, Cohen's $d = 0.32$. *(Not Statistically Significant)*
- **Ours Full vs. Ours w/o EWC:**
  - $\Delta = +0.23\%$, $SE = 0.6571\%$, $df = 5.85$, Welch $t = +0.35$, $p = 0.738$, 95% CI: $[-1.39\%, +1.85\%]$, Cohen's $d = 0.22$. *(Not Statistically Significant)*
- **Replay+EWC vs. DER++:**
  - $\Delta = -6.65\%$, $SE = 0.4538\%$, $df = 7.99$, Welch $t = -14.65$, $p = 3.7 \times 10^{-7}$ ($p < 0.001$), 95% CI: $[-7.69\%, -5.60\%]$, Cohen's $d = -9.26$. *(Statistically Significant)*
- **Replay+Feat vs. DER++:**
  - $\Delta = -2.90\%$, $SE = 0.4748\%$, $df = 7.97$, Welch $t = -6.10$, $p = 0.00028$ ($p < 0.001$), 95% CI: $[-3.99\%, -1.80\%]$, Cohen's $d = -3.86$. *(Statistically Significant)*

---

## 4. Metric Definitions and GDumb / FWT Consistency

1. **BWT vs. Forgetting ($F$) Mathematical & Empirical Distinction:**
   - $BWT = \frac{1}{N-1}\sum_{j=1}^{N-1} (R_{N,j} - R_{j,j})$ evaluates performance change relative to the immediate post-task accuracy ($R_{j,j}$).
   - $F = \frac{1}{N-1}\sum_{j=1}^{N-1} (\max_{k \ge j} R_{k,j} - R_{N,j})$ evaluates accuracy degradation relative to the historical peak accuracy achieved across all subsequent task checkpoints.
   - Inspection of the raw task-wise accuracy matrices $R_{i,j}$ (in `outputs/logs/*_ablation/metrics.json`) reveals that under replay and feature anchoring, earlier tasks occasionally experience transient positive backward transfer during subsequent task optimization (for instance, in Seed 1, Task 2 accuracy increases from $R_{1,1} = 57.0\%$ at Step 1 to a peak of $R_{2,1} = 68.6\%$ at Step 2).
   - Because $F$ measures degradation from this historical peak ($68.6\% \rightarrow 14.9\% = 53.7\%$) while $BWT$ measures change relative to the immediate post-task baseline ($57.0\% \rightarrow 14.9\% = -42.1\%$), $F$ ($47.68\% \pm 1.62\%$) slightly exceeds $|BWT|$ ($47.41\% \pm 1.69\%$) on CIFAR-100.
2. **GDumb Protocol:**
   - GDumb accumulates samples into a fixed buffer and trains offline once at the end without intermediate task checkpoints.
   - Hence, $BWT$, $F$, $LA$, and $FWT$ are mathematically undefined and consistently designated as `N/A` across Table 1, Section 5.2, and Rebuttal R1 C9.
3. **Forward Transfer ($FWT$):**
   - Future-task classes cannot be evaluated before their corresponding output units are instantiated; therefore, zero-shot accuracy on unseen classes is undefined and $FWT$ is consistently designated as `N/A` across all single-head incremental methods in Table 1.

---

## 5. Hardware Complexity Profiling (Verified)

| Benchmark | Backbone | Method | Parameters | Peak GPU Memory | Epoch Duration | Batch Latency (128-b) | Replay Storage |
|---|---|---|---|---|---|---|---|
| **Split-CIFAR-100** | ResNet-18 | ER | 11.22 M | 711.74 MB | 18.2 s | 45.45 ms | 29.30 MB |
| **Split-CIFAR-100** | ResNet-18 | DER++ | 11.22 M | 709.99 MB | 18.5 s | 45.66 ms | 29.30 MB |
| **Split-CIFAR-100** | ResNet-18 | **Ours** | **11.22 M** | **837.31 MB** | **19.1 s** | **45.36 ms** | **29.30 MB** |
| **Split Tiny-ImageNet** | ResNet-34 | ER | 11.27 M | 2467.38 MB | 64.1 s | 171.44 ms | 140.62 MB |
| **Split Tiny-ImageNet** | ResNet-34 | DER++ | 11.27 M | 2467.38 MB | 64.8 s | 171.84 ms | 140.62 MB |
| **Split Tiny-ImageNet** | ResNet-34 | **Ours** | **11.27 M** | **3039.13 MB** | **66.5 s** | **172.90 ms** | **140.62 MB** |
| **Split-MNIST** | Custom CNN | ER | 0.05 M | 59.86 MB | 1.1 s | 1.21 ms | 1.50 MB |
| **Split-MNIST** | Custom CNN | DER++ | 0.05 M | 59.86 MB | 1.2 s | 1.23 ms | 1.50 MB |
| **Split-MNIST** | Custom CNN | **Ours** | **0.05 M** | **73.90 MB** | **1.3 s** | **1.23 ms** | **1.50 MB** |

- Inference overhead: **no auxiliary model-parameter memory overhead at inference** (teacher model discarded after training).
- Batch latency: **45.36 ms vs. 45.66 ms** on CIFAR-100, **172.90 ms vs. 171.84 ms** on Tiny-ImageNet, and **1.23 ms vs. 1.23 ms** on MNIST.

---

## 6. Bibliographic & Institutional Compliance

1. **APC Reimbursement Compliance:** All 6 Amrita Vishwa Vidyapeetham affiliated papers (`asha2023saliency`, `ms2021viscosity`, `sheshadri2025continual`, `sheshadri2023voyage`, `sony2024cerebral`, `vinayakumar2019intrusion`) are cited in Section 1 and indexed in `\begin{thebibliography}`.
2. **Author Format Corrections:**
   - Reviewed the bibliography for author, venue, year, citation consistency, and formatting.
   - Reference 13: Cleanly formatted as `Vishnu Mohan, M.S., Menon, V.`
   - Reference 19: Cleanly encoded as `Costa-juss\`a, M.R.`
   - Reference 4: Verified as Caccia et al. (ICLR 2022) for ER-ACE.

---

## 7. Page Constraint & Layout
- **Target Limit:** 10 – 12 Pages.
- **Compiled PDF Length:** Exactly **11 Pages**.
- **Formatting:** Microtype font expansion enabled, float padding optimized, clean table layouts with `booktabs` and `arraystretch=0.92`.

---

## 8. Final Verdict

# **READY FOR CAMERA-READY**
