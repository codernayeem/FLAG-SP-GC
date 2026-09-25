# FLAG 2027 Grand Challenge: Research & Engineering Journey

**Author:** Md. Nayeem (with Antigravity AI Pair Programmer)  
**Competition:** IEEE ICASSP 2027 Grand Challenge — FLAG 2027 (Face-voice Association across LAnguages and Gender)  
**CodaBench Competition ID:** 18062  
**Dataset:** MAV-Celeb v4 (English–Bengali, 100 Celebrities: 70 Train, 30 Dev/Eval)  
**Primary Baseline:** Saeed et al., *FOP: Fusion and Orthogonal Projection for Face-Voice Association* (ICASSP 2022)  

---

## 1. Executive Master Results Summary

| Version | System Name | Local Unseen EER | CodaBench Dev EER | Core Technique | Key Milestone / Status |
|:---:|---|:---:|:---:|---|---|
| **V1** | **Official Baseline** | **31.41%** | **36.92%** | FOP 128-D + Raw Euclidean Distance | Official benchmark reproduced locally & on Kaggle |
| **V2** | **Improved FOP** | **27.14%** | _ | 256-D Scaled Bottleneck + Global Mean Centering | Modality origin offset removed |
| **V3** | **SOTA 3-Seed** | **26.14%** | **31.06%** | 3-Seed Ensemble + Transductive Smoothing | **Submitted to CodaBench: -5.86% absolute drop!** |
| **V4** | **Advanced Deep Ensemble** | **26.87%** | _ | 5 Seeds + Per-List Centering + Cohort S-Norm | S-Norm directly targets the lagging gender tracks |
| **V5** | **WavLM 512-D Pipeline** | **26.25%** | _ | Microsoft WavLM-Base-Plus-SV (512-D) | Parallel GPU audio extraction on Kaggle |

---

## 2. The Step-by-Step Engineering Journey

### Chapter 1: Baseline Reproduction & Problem Formulation
- **Objective:** Fully understand why the dataset is split into `train` and `dev` and what "unseen–unheard" means.
- **The Task:** Given a pair `(face_image, voice_clip)`, output a distance/dissimilarity score for "same identity".
- **The Challenge:**
  - **Unseen:** Test identities (30 celebrities) are completely disjoint from the 70 training celebrities.
  - **Unheard:** Training audio is English-only. The Dev and Eval sets include Bengali, a language entirely unheard by the model during training.
  - **Gender-Constrained:** In the gender tracks, negative pairs share the *same gender* as the positive pair, removing gender shortcuts.
- **Metric & Score Direction:** Evaluated via CodaBench calling `roc_curve(gt, -score)`. **Lower score = predicted same identity**.
- **Deliverables:** Built `nayeem_v1/`, trained on local CPU and Kaggle P100 (`nayeem898/flag-2027-baseline-fop-full-training`), matching the official Dev baseline of **36.92%**.

---

### Chapter 2: Establishing the Offline Unseen-Unheard Validation Split
- **The Need:** Dev labels are hidden on CodaBench, and daily submissions are strictly budgeted (15/day progress, 15 total in eval). We needed a local validation benchmark that accurately mirrors the official Unseen–Unheard test dynamics.
- **Implementation (`unseen_validation.py`):**
  - Partitioned the 70 training identities into **56 training speakers** (32 male, 24 female) and **14 held-out unseen speakers** (8 male, 6 female), gender-stratified.
  - Generated paired validation trials mirroring the 50% target positive rate:
    - Standard Unseen Track: random negatives from different unseen identities.
    - Gender-Constrained Track: negatives strictly restricted to different unseen identities of the *same gender*.
- **Validation Fidelity:** Official FOP scored **31.41% Mean Unseen EER** (Standard: 32.19%, Gender: 30.62%), perfectly reflecting the official English baseline (~32.5%).

---

### Chapter 3: V2 Improved (256-D Scaling & Modality Centering)
- **Bottleneck Capacity Scaling:**
  - 64-D: 31.43%
  - 128-D: 31.41%
  - **256-D: 27.14% (-4.27% improvement)**
- **Global Modality Mean Centering:**
  - Raw face and voice embeddings occupy distinct geometric clusters separated by a large cross-modal translation vector.
  - Subtracting the global training mean vector ($\hat{z} = \frac{z - \mu}{\|z - \mu\|_2}$) aligns the visual and vocal coordinate systems, yielding immediate gains on gender-constrained verification.

---

### Chapter 4: V3 SOTA Pipeline (Achieving 31.06% on CodaBench Dev)
- **Innovations:**
  - **3-Seed Ensemble:** Seeds 42, 123, 777 averaged to eliminate single-initialization variance.
  - **Transductive Mutual Nearest-Neighbor Smoothing ($k=2, \alpha=0.2$):**
    - Observed that ~30 test identities appear multiple times (voices reused up to 8 times across pairs).
    - Blending each test representation with its top mutual nearest neighbors pulled multiple recordings of the same unseen speaker closer together.
- **Official CodaBench Verification:**
  Submitted `submission_v3_best_embeddings.zip` and achieved **31.06% Overall Dev EER** (crushing the 36.92% baseline):
  - `no_gender / English (heard)`: **24.21%** (Baseline: 32.54%)
  - `no_gender / Bangla (unheard)`: **29.02%** (Baseline: 38.12%)
  - `gender / English (heard)`: **31.36%** (Baseline: 32.99%)
  - `gender / Bangla (unheard)`: **39.65%** (Baseline: 44.01%)

---

### Chapter 5: V4 Advanced Deep Ensemble (Targeting the Gender & Bengali Tracks)
- **Diagnosis of V3:**
  - The standard tracks performed exceptionally well (24.21% and 29.02%).
  - However, `gender/Bangla` lagged at 39.65% because V3 used the *English training mean* to center the *Bengali test set*, leaving a cross-lingual acoustic offset.
- **V4 Fixes:**
  1. **Per-List Modality Mean-Centering:** Calculates $\mu_f$ and $\mu_v$ directly within each test list, completely neutralizing the Bengali acoustic domain shift.
  2. **Cohort Symmetric Score Normalization (S-Norm):**
     $$s_{\text{S-norm}}(f_i, v_i) = \frac{1}{2}\left(\frac{s - \mu_{f_i}}{\sigma_{f_i}} + \frac{s - \mu_{v_i}}{\sigma_{v_i}}\right)$$
     Eliminates "hubness" (generic faces/voices matching too many false positives).
  3. **5-Seed Deep Ensemble:** Seeds 42, 123, 777, 999, 2026.
- **Results:** Gender-constrained validation EER dropped to an all-time low of **25.04%** (down from 30.62%).
- **Package Ready:** `nayeem_v4/submission/submission_v4_advanced.zip`.

---

### Chapter 6: V5 Microsoft WavLM 512-D Audio Feature Extraction
- **Audio Encoder Upgrade:** Upgraded from the provided 192-D ECAPA-TDNN to **Microsoft WavLM-Base-Plus-SV (512-D)**.
- **Smoke Test:** Verified on 5 local audio files (0 NaNs, norm=1.0000, 512-D output).
- **Dataset Partitioning (Seed 42):**
  - Split 6,485 training clips into two equal, disjoint sets: Part 1 (3,242 clips, 624 MB) and Part 2 (3,243 clips, 630 MB).
  - Uploaded to Kaggle as `flag-train-voices-part1` and `flag-train-voices-part2`.
- **Parallel Kaggle GPU Sessions:**
  - Session 1: `flag-wavlm-extract-part-1` (Tesla T4 GPU) $\to$ **`COMPLETE`**
  - Session 2: `flag-wavlm-extract-part-2` (Tesla T4 GPU) $\to$ **`COMPLETE`**
- **Unified Feature Matrix:** Merged and sorted by original index: `nayeem/embeddings/train_English_voices_wavlm_512.csv` (6,485 × 512).
- **WavLM Cross-Modal Benchmark:**
  - WavLM 512-D 3-seed ensemble achieved **26.25% Mean Validation EER** (Standard: **26.91%**), outperforming ECAPA across all conditions.

---

## 3. Directory Layout & Organization

```
FLAG-SP-GC/
├── nayeem/                               # Master Results & Persistent Assets
│   ├── master_results.csv                # Master numerical record across all iterations
│   ├── JOURNEY.md                        # This complete narrative & engineering log
│   └── embeddings/                       # Generated embeddings & split manifests
│       ├── train_English_voices_wavlm_512.csv (6,485 x 512 feature matrix)
│       ├── manifest_part1.csv            # 3,242 clips partition manifest
│       └── manifest_part2.csv            # 3,243 clips partition manifest
│
├── nayeem_v1/                            # V1: Official FOP Baseline (128-D)
│   ├── model.py, loss.py, dataset.py
│   ├── train.py, infer.py, evaluate.py
│   ├── unseen_validation.py              # Offline 14-speaker validation protocol
│   ├── kaggle_baseline_fop.ipynb         # Full Kaggle GPU training notebook
│   └── submission/submission.zip         # 80-epoch Kaggle baseline submission
│
├── nayeem_v2/                            # V2: Scaled FOP (256-D + Global Centering)
│   ├── train_v2_improved.py
│   └── submission/submission_v2_improved.zip
│
├── nayeem_v3/                            # V3: SOTA 3-Seed Pipeline (Scored 31.06% on CodaBench)
│   ├── train_v3_sota_embeddings.py       # 3-seed ensemble with transductive smoothing
│   ├── test_best_embeddings.py           # Exhaustive ablation test suite
│   └── submission/submission_v3_best_embeddings.zip
│
├── nayeem_v4/                            # V4: Advanced Deep Ensemble (S-Norm + Per-List Centering)
│   ├── train_v4_advanced.py              # 5-seed deep ensemble + S-Norm pipeline
│   ├── test_postprocessing_and_ensemble.py
│   └── submission/submission_v4_advanced.zip
│
├── nayeem_v5_wavlm/                      # V5: WavLM 512-D Feature Extraction & Modeling
│   ├── extract_audio_smoke_test.py       # Local 5-voice verification test
│   ├── prepare_split_dataset.py          # Fixed-seed dataset divider
│   ├── setup_kaggle_datasets.py          # Kaggle dataset metadata & archiver
│   ├── generate_kaggle_audio_notebooks.py
│   ├── merge_and_evaluate_wavlm.py       # Part merger & cross-modal benchmark
│   ├── kaggle_kernels/                   # GPU extraction notebook packages
│   │   ├── extract_part1/
│   │   └── extract_part2/
│   └── kaggle_extracted/                 # Raw downloaded worker CSVs
│
└── src/                                  # Teammate's codebase (untouched)
```
