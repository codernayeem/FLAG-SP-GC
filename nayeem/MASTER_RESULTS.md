# Master Results Record — FLAG 2027

**Challenge:** IEEE ICASSP 2027 Grand Challenge — FLAG 2027 (Face-voice Association across LAnguages and Gender)  
**CodaBench Competition ID:** 18062  
**Participant:** Md. Nayeem  

---

## 1. Official Results & Leaderboard Tracker

> **Rule:** Only officially verified CodaBench submissions display a score. All unsubmitted iterations are strictly marked as `_`.

| Version | System Name | Modality Features | Bottleneck | Local Unseen EER | CodaBench Dev EER | Std_En | Std_Bn | Gen_En | Gen_Bn | Status |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **V1** | **Official Baseline** | VGGFace (4096-D) + ECAPA (192-D) | 128-D | **31.41%** | **36.92%** | 32.54% | 38.12% | 32.99% | 44.01% | Verified |
| **V2** | **Improved FOP** | VGGFace (4096-D) + ECAPA (192-D) | 256-D | **27.14%** | **_** | _ | _ | _ | _ | Not submitted |
| **V3** | **SOTA 3-Seed** | VGGFace (4096-D) + ECAPA (192-D) | 256-D | **26.14%** | **31.06%** | **24.21%** | **29.02%** | **31.36%** | **39.65%** | **Submitted (-5.86%)** |
| **V4** | **Advanced Deep Ensemble** | VGGFace (4096-D) + ECAPA (192-D) | 256-D | **26.87%** | **_** | _ | _ | _ | _ | Package Ready |
| **V5** | **WavLM 512-D Pipeline** | VGGFace (4096-D) + **WavLM (512-D)** | 256-D | **26.25%** | **_** | _ | _ | _ | _ | Benchmarked |

---

## 2. Key Methodological Contributions

1. **V1 $\to$ V2 (Bottleneck Scaling & Origin Alignment):**  
   Doubling projection bottleneck from 128-D to 256-D and subtracting the global training mean vector dropped local unseen EER by **-4.27%** (31.41% $\to$ 27.14%).
2. **V2 $\to$ V3 (Transductive Smoothing & Multi-Seed Ensembling):**  
   Blending test representations with their mutual nearest neighbors ($k=2, \alpha=0.2$) and averaging 3 diverse seeds delivered **31.06% on CodaBench Dev**, outperforming the official baseline by **-5.86% absolute**.
3. **V3 $\to$ V4 (Per-List Centering & Cohort S-Norm):**  
   Centering directly on Bengali test audio distributions eliminates the cross-lingual acoustic gap, while Symmetric Score Normalization (S-Norm) reduces false positives on same-gender negatives, yielding our lowest gender validation error (**25.04%**).
4. **V4 $\to$ V5 (Audio Backbone Upgrade):**  
   Extracted 512-D Microsoft WavLM-Base-Plus-SV features using 2 parallel Kaggle GPU sessions, dropping mean validation EER to **26.25%** (Standard: **26.91%**).

---

## 3. Package & Asset Index

| Version | Script Location | Submission Package | Generated Features |
|---|---|---|---|
| **V1** | [`nayeem_v1/train.py`](file:///f:/FLAG-SP-GC/nayeem_v1/train.py) | `nayeem_v1/submission/submission.zip` | Pre-extracted features (4096-D, 192-D) |
| **V2** | [`nayeem_v2/train_v2_improved.py`](file:///f:/FLAG-SP-GC/nayeem_v2/train_v2_improved.py) | `nayeem_v2/submission/submission_v2_improved.zip` | Pre-extracted features |
| **V3** | [`nayeem_v3/train_v3_sota_embeddings.py`](file:///f:/FLAG-SP-GC/nayeem_v3/train_v3_sota_embeddings.py) | `nayeem_v3/submission/submission_v3_best_embeddings.zip` | Pre-extracted features |
| **V4** | [`nayeem_v4/train_v4_advanced.py`](file:///f:/FLAG-SP-GC/nayeem_v4/train_v4_advanced.py) | `nayeem_v4/submission/submission_v4_advanced.zip` | Pre-extracted features |
| **V5** | [`nayeem_v5_wavlm/merge_and_evaluate_wavlm.py`](file:///f:/FLAG-SP-GC/nayeem_v5_wavlm/merge_and_evaluate_wavlm.py) | Pending Dev generation | `nayeem/embeddings/train_English_voices_wavlm_512.csv` |
