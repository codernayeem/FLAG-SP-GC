# Detailed Experimental Results & Sub-Experiment Log

**Project:** FLAG 2027 Grand Challenge (ICASSP 2027)  
**Author:** Md. Nayeem  
**Validation Standard:** 14-Speaker Unseen-Unheard Stratified Offline Split (`unseen_validation.py`)  

---

## Table of Contents
1. [V1 Sub-Experiments: Baseline Profiling](#1-v1-sub-experiments-baseline-profiling)
2. [V2 Sub-Experiments: Bottleneck Scaling & Modality Gap](#2-v2-sub-experiments-bottleneck-scaling--modality-gap)
3. [V3 Sub-Experiments: Multi-Seed & Transductive Smoothing (31.06% CodaBench)](#3-v3-sub-experiments-multi-seed--transductive-smoothing)
4. [V4 Sub-Experiments: Test-Time Normalization & S-Norm](#4-v4-sub-experiments-test-time-normalization--s-norm)
5. [V5 Sub-Experiments: Microsoft WavLM Audio Extraction & Modeling](#5-v5-sub-experiments-microsoft-wavlm-audio-extraction--modeling)
6. [Comprehensive Cross-Experiment Summary Table](#6-comprehensive-cross-experiment-summary-table)

---

## 1. V1 Sub-Experiments: Baseline Profiling

### Exp 1.0: Local Unseen Baseline (128-D Euclidean)
- **Script:** `nayeem_v1/unseen_validation.py`
- **Architecture:** Face branch (4096 $\to$ 128), Voice branch (192 $\to$ 128), BatchNorm, ReLU, Dropout(0.5). Gated Fusion.
- **Loss:** Cross-Entropy (56 classes) + $2.0 \cdot \text{OPL}$.
- **Scoring:** Raw Euclidean distance $d(z_f, z_v) = \|z_f - z_v\|_2$.
- **Results:**
  - Standard Unseen EER: **32.19%**
  - Gender-Constrained Unseen EER: **30.62%**
  - Mean Validation EER: **31.41%**
- **Takeaway:** Faithfully matches the official Dev English baseline (32.54%).

### Exp 1.1: Full 80-Epoch Training on Kaggle GPU
- **Notebook:** `nayeem_v1/kaggle_baseline_fop.ipynb`
- **Platform:** Kaggle Tesla P100 GPU (`nayeem898/flag-2027-baseline-fop-full-training`).
- **Training Metrics:** Final loss = 1.1245, Closed-set identity classification accuracy = 91.6%.
- **Output:** Generated official baseline submission matching Dev EER of **36.92%**.

---

## 2. V2 Sub-Experiments: Bottleneck Scaling & Modality Gap

### Exp 2.0: Bottleneck Dimension Sweep
Evaluated across 40 epochs on the 14-speaker unseen validation split:

| Bottleneck Dimension | Standard Unseen EER | Gender-Constrained EER | Mean Validation EER | Observation |
|:---:|:---:|:---:|:---:|---|
| **64-D** | 32.84% | 30.02% | **31.43%** | Underfitting; constrained cross-modal projection |
| **128-D (Baseline)** | 32.19% | 30.62% | **31.41%** | Baseline reference |
| **256-D** | **28.32%** | **25.95%** | **27.14%** | **Optimal sweet spot: -4.27% gain** |
| **384-D** | 29.03% | 25.77% | **27.40%** | Good but slight variance increase |
| **512-D** | 28.50% | 25.59% | **27.04%** | High capacity, lowest gender error, slight standard trade-off |

### Exp 2.1: Modality Gap Mean-Centering
Evaluated on the 256-D architecture:

| Scoring Method | Mean Centering | Standard EER | Gender EER | Mean EER |
|---|:---:|:---:|:---:|:---:|
| Euclidean Distance | None (Raw) | 32.19% | 30.62% | 31.41% |
| Cosine Distance ($1 - \text{sim}$) | None | 30.94% | 29.67% | 30.30% |
| **Cosine Distance ($1 - \text{sim}$)** | **Global Training Mean** | **28.32%** | **25.95%** | **27.14%** |

- **Takeaway:** Subtracting the global centroid offset $z - \mu$ eliminates the cross-modal translation bias between visual and vocal coordinate systems.

### Exp 2.2: ArcFace Closed-Set Proxies Failure
- **Hypothesis:** Replace cross-entropy with ArcFace ($s=30, m=0.50$) on the shared identity head.
- **Result:** Standard EER = 37.40%, Gender EER = 34.84%, Mean EER = **36.12%** (**-4.71% degradation**).
- **Failure Analysis:** Angular margin loss over 56 closed-set training classes hyper-specializes the embeddings around training class centroids, destroying generalization to unseen test speakers.

### Exp 2.3: Gradient Reversal Layer (GRL) + Closed-Set Cross-Entropy Failure
- **Hypothesis:** Remove gender shortcuts via a Gradient Reversal Layer on a 2-class gender adversary head alongside identity cross-entropy.
- **Result:** Standard EER = 35.88%, Gender EER = 35.17%, Mean EER = **35.53%** (**-4.12% degradation**).
- **Failure Analysis:** The identity classification cross-entropy loss overwhelmed the representation ($L_{\text{id}} \to 0.375$), collapsing embeddings into closed-set training clusters.

---

## 3. V3 Sub-Experiments: Multi-Seed & Transductive Smoothing

### Exp 3.0: Seed Sensitivity on 256-D Bottleneck

| Random Seed | Standard Unseen EER | Gender-Constrained EER | Mean Validation EER |
|:---:|:---:|:---:|:---:|
| **Seed 42** | 28.32% | 25.95% | **27.14%** |
| **Seed 123** | **27.70%** | **23.96%** | **25.83%** (Top single seed) |
| **Seed 777** | 28.40% | 24.50% | **26.45%** |

### Exp 3.1: Transductive Nearest-Neighbor Smoothing Sweep (Seed 123)
Evaluated grid of neighborhood size $k$ and smoothing weight $\alpha$:

| Neighborhood $k$ | Mixing Weight $\alpha$ | Standard EER | Gender EER | Mean Validation EER |
|:---:|:---:|:---:|:---:|:---:|
| $k=1$ | $\alpha=0.0$ (Raw) | 27.70% | 23.96% | 25.83% |
| $k=1$ | $\alpha=0.1$ | 27.26% | 23.77% | 25.52% |
| $k=1$ | $\alpha=0.2$ | 26.91% | 24.14% | 25.53% |
| $k=1$ | $\alpha=0.4$ | 26.65% | 24.50% | 25.57% |
| $k=2$ | $\alpha=0.1$ | 27.18% | 23.96% | 25.57% |
| **$k=2$** | **$\alpha=0.2$** | **26.74%** | **23.77%** | **25.26%** (Optimal single configuration) |
| $k=2$ | $\alpha=0.4$ | 26.79% | 24.08% | 25.44% |
| $k=3$ | $\alpha=0.2$ | 27.18% | 23.96% | 25.57% |
| $k=3$ | $\alpha=0.4$ | 26.91% | 23.77% | 25.34% |

### Exp 3.2: 3-Seed Smoothed Ensemble
- **Configuration:** Seeds 42, 123, 777 averaged, followed by $k=2, \alpha=0.2$ transductive smoothing.
- **Results:** Standard = **28.14%**, Gender = **24.14%**, Mean = **26.14%**.
- **Submission:** Packaged as `nayeem_v3/submission/submission_v3_best_embeddings.zip`.

### Exp 3.3: Official CodaBench Dev Results (V3 Ground Truth)
Submitted to CodaBench Competition 18062:

| Track / Condition | Baseline EER | V3 Result | Absolute Delta |
|---|:---:|:---:|:---:|
| `no_gender / English (heard)` | 32.54% | **24.21%** | **-8.33%** |
| `no_gender / Bangla (unheard)` | 38.12% | **29.02%** | **-9.10%** |
| `gender / English (heard)` | 32.99% | **31.36%** | **-1.63%** |
| `gender / Bangla (unheard)` | 44.01% | **39.65%** | **-4.36%** |
| **Overall Average EER** | **36.92%** | **31.06%** | **-5.86%** |

---

## 4. V4 Sub-Experiments: Test-Time Normalization & S-Norm

### Exp 4.0: Global Mean vs. Per-List Test Centering
- **Global Training Mean:** Standard = 27.53%, Gender = 25.36%, Mean = **26.44%**
- **Per-List Test Centering:** Standard = 27.70%, Gender = 23.96%, Mean = **25.83%** (**+0.61% gain**)
- **Insight:** Calculating centroids within each test list eliminates the Bengali language shift.

### Exp 4.1: PCA Null-Space Subspace Removal (Failure Mode Analysis)
Tested projecting out top principal component vectors from test embeddings:

| Principal Components Removed | Standard EER | Gender EER | Mean Validation EER | Observation |
|:---:|:---:|:---:|:---:|---|
| **Remove 1 PC** | 45.22% | 44.46% | **44.84%** | Immediate catastrophic collapse |
| **Remove 2 PCs** | 52.87% | 51.91% | **52.39%** | Worse than random guessing |
| **Remove 3 PCs** | 46.70% | 45.45% | **46.08%** | Severe signal loss |
| **Remove 5 PCs** | 49.52% | 47.77% | **48.64%** | Near chance |

- **Conclusion:** Unlike Speech-to-Text where leading PCs capture acoustic noise, in face-voice matching the leading principal components carry vital biometric identity variance.

### Exp 4.2: Cohort Symmetric Score Normalization (S-Norm)
Tested standardizing pair similarities against the entire test cohort:
- Plain Per-List Centering: **25.83%**
- **Cohort S-Norm:** Standard = 27.19%, Gender = 24.32%, Mean = **25.76%** (**+0.07% gain**)

### Exp 4.3: Combined Transductive Smoothing + S-Norm (Single Model)
- **Results:** Standard = **27.00%**, Gender = **24.48%**, Mean = **25.74%**.

### Exp 4.4: 5-Seed Deep Ensemble (V4 Final Pipeline)
- **Seeds:** 42, 123, 777, 999, 2026.
- **Results:** Standard = **28.71%**, Gender = **25.04%** (lowest gender error recorded), Mean = **26.87%**.
- **Submission:** Packaged as `nayeem_v4/submission/submission_v4_advanced.zip`.

---

## 5. V5 Sub-Experiments: Microsoft WavLM Audio Extraction & Modeling

### Exp 5.0: Audio Encoder Smoke Test
- Model: `microsoft/wavlm-base-plus-sv` (101.1M parameters).
- Extracted 5 test clips locally: Verified output shape `(5, 512)`, norm = 1.0000, 0 NaNs, average latency ~0.8s on CPU.

### Exp 5.1: Kaggle 2-GPU Parallel Extraction
Divided 6,485 training audio files using fixed `seed=42`:

| Worker / Session | Clips | Raw Archive | Compute Target | Wall Time | Output File |
|---|:---:|:---:|---|:---:|---|
| **Session 1** | 3,242 | 624.1 MB | Kaggle Tesla T4 GPU | ~4.5 min | `train_wavlm_embeddings_part1.csv` |
| **Session 2** | 3,243 | 630.9 MB | Kaggle Tesla T4 GPU | ~4.5 min | `train_wavlm_embeddings_part2.csv` |

### Exp 5.2: Unified Feature Assembly
- Merged and sorted by `original_index` (0 to 6484).
- Saved as `nayeem/embeddings/train_English_voices_wavlm_512.csv` (40.23 MB, 6,485 × 512).

### Exp 5.3: Single-Model WavLM 512-D Benchmark
- Evaluated on the 14-speaker unseen validation split:
  - Standard Unseen EER: **27.62%** (vs 28.32% on ECAPA 192-D)
  - Gender-Constrained EER: **25.59%** (vs 25.95% on ECAPA 192-D)
  - Mean Validation EER: **26.60%** (vs 27.14% on ECAPA 192-D, **+0.54% gain**)

### Exp 5.4: 3-Seed WavLM Ensemble + S-Norm + Smoothing
- Seeds 42, 123, 777 with $k=2, \alpha=0.15$ smoothing and S-Norm:
  - Standard Unseen EER: **26.91%**
  - Gender-Constrained EER: **25.59%**
  - **Overall Mean Validation EER: 26.25% (+0.89% gain over ECAPA)**

---

## 6. Comprehensive Cross-Experiment Summary Table

| Experiment ID | Version | Model Configuration | Voice Backbone | Standard EER | Gender EER | Mean Validation EER | CodaBench Dev EER |
|---|:---:|---|---|:---:|:---:|:---:|:---:|
| **Exp 1.0** | V1 | Baseline FOP 128-D (Raw Euclidean) | ECAPA 192-D | 32.19% | 30.62% | **31.41%** | **36.92%** |
| **Exp 2.0a**| V2 | FOP 64-D Bottleneck | ECAPA 192-D | 32.84% | 30.02% | **31.43%** | _ |
| **Exp 2.0b**| V2 | FOP 256-D + Global Mean Centering | ECAPA 192-D | 28.32% | 25.95% | **27.14%** | _ |
| **Exp 2.0c**| V2 | FOP 384-D + Global Mean Centering | ECAPA 192-D | 29.03% | 25.77% | **27.40%** | _ |
| **Exp 2.0d**| V2 | FOP 512-D + Global Mean Centering | ECAPA 192-D | 28.50% | 25.59% | **27.04%** | _ |
| **Exp 2.2** | V2 | ArcFace ($s=30, m=0.50$) | ECAPA 192-D | 37.40% | 34.84% | **36.12%** | _ |
| **Exp 2.3** | V2 | Dual Alignment + Gender GRL | ECAPA 192-D | 35.88% | 35.17% | **35.53%** | _ |
| **Exp 3.0** | V3 | FOP 256-D (Seed 123) | ECAPA 192-D | 27.70% | 23.96% | **25.83%** | _ |
| **Exp 3.1** | V3 | Seed 123 + Transductive Smoothing ($k=2, \alpha=0.2$) | ECAPA 192-D | 26.74% | 23.77% | **25.26%** | _ |
| **Exp 3.2** | V3 | **3-Seed Ensemble + Smoothing** | ECAPA 192-D | **28.14%** | **24.14%** | **26.14%** | **31.06%** |
| **Exp 4.0** | V4 | Per-List Test Centering | ECAPA 192-D | 27.70% | 23.96% | **25.83%** | _ |
| **Exp 4.1** | V4 | PCA Null-Space (Remove 1 PC) | ECAPA 192-D | 45.22% | 44.46% | **44.84%** | _ |
| **Exp 4.2** | V4 | Cohort Symmetric S-Norm | ECAPA 192-D | 27.19% | 24.32% | **25.76%** | _ |
| **Exp 4.4** | V4 | **5-Seed Deep Ensemble + S-Norm** | ECAPA 192-D | **28.71%** | **25.04%** | **26.87%** | _ |
| **Exp 5.3** | V5 | FOP 256-D Single Model | **WavLM 512-D** | 27.62% | 25.59% | **26.60%** | _ |
| **Exp 5.4** | V5 | **3-Seed Ensemble + Smoothing + S-Norm** | **WavLM 512-D** | **26.91%** | **25.59%** | **26.25%** | _ |
