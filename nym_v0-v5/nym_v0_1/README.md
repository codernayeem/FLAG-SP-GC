# nym_v0_1: Foundation Embeddings Cross-Modal Verification Benchmark

**nym_v0_1** establishes the local baseline evaluation suite using extracted foundation model embeddings. It evaluates cross-modal biometric matching across **8 distinct embedding spaces** (4 Face representations + 4 Voice representations) using a strict **5-fold speaker-disjoint cross-validation protocol mirroring the official dev set constraints**.

---

## 1. Validation Protocol & Design

To guarantee zero test-train leakage and replicate the official challenge dev benchmark structure:
- **Speaker-Disjoint 5-Fold Partition**:
  - 70 unique identities partitioned into 5 balanced folds (56 train speakers, 14 validation speakers).
  - No speaker in the training split ever appears in the validation split.
- **Twin Evaluation Tracks per Fold**:
  1. `val_no_gender`: 1:1 ratio of true positive pairs to unconstrained imposter negative pairs (imposter speaker can be any gender).
  2. `val_gender`: 1:1 ratio of true positive pairs to strictly same-gender imposter negative pairs (harder verification track, gender bias eliminated).
- **Metric**: Standard Equal Error Rate (EER %). Evaluated per track and as the unweighted macro average (`Overall EER`).

---

## 2. Embedding Spaces Evaluated

| Modality | Model Name | Architecture | Embedding Dim | Norm |
| :--- | :--- | :--- | :--- | :--- |
| **Face** | `facenet` | Inception-ResNet-v1 (VGGFace2) | 512-D | Unit Sphere L2 |
| **Face** | `adaface` | IR-50 Adaptive Margin (WebFace4M) | 512-D | Unit Sphere L2 |
| **Face** | `arcface_buffalo` | ResNet-50 Buffalo_L (InsightFace) | 512-D | Unit Sphere L2 |
| **Face** | `arcface_r100` | Deep ResNet-100 (Glint360k) | 512-D | Unit Sphere L2 |
| **Voice** | `wavlm_full` | Microsoft WavLM Large SV (Full Clip) | 512-D | Unit Sphere L2 |
| **Voice** | `wavlm_seg_mean` | Microsoft WavLM Large SV (Chunk Mean) | 512-D | Unit Sphere L2 |
| **Voice** | `ecapa_full` | SpeechBrain ECAPA-TDNN (Full Clip) | 192-D | Unit Sphere L2 |
| **Voice** | `ecapa_seg_mean` | SpeechBrain ECAPA-TDNN (Chunk Mean) | 192-D | Unit Sphere L2 |

*(Note: WeSpeaker ResNet-293 LM is currently finishing extraction on Kaggle and will be added in v0.2).*

---

## 3. 5-Fold Cross-Validation Benchmark Results

All evaluations were executed locally across all 5 folds on identical speaker-disjoint splits:

| Rank | Model / Architecture | No-Gender EER (%) | Gender EER (%) | Overall CV EER (%) | Key Characteristic |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 🥇 **1** | **Rank-Level Tri-Model Fusion** | **30.37 ± 3.12** | **40.73 ± 3.88** | **35.55 ± 2.85** | **FN-ECAPA (65%) + R100-ECAPA (20%) + FN-WavLM (15%)** |
| 🥈 **2** | `facenet + ecapa_full` | **31.13 ± 3.15** | **40.78 ± 4.19** | **35.96 ± 3.04** | Best single projection head |
| 🥉 **3** | `facenet + ecapa_seg_mean` | 31.26 ± 3.23 | 40.83 ± 3.98 | 36.04 ± 2.94 | Chunk pooled ECAPA representation |
| 4 | **Top-4 Ensemble (Average)** | 32.11 ± 3.44 | 43.12 ± 3.27 | 37.62 ± 2.81 | Unweighted mean of top 4 heads |
| 5 | **Meta-Learner: Logistic Regression** | 36.24 ± 2.88 | 40.80 ± 4.71 | 38.52 ± 3.58 | Calibrated multi-head logistic stacker |
| 6 | **Meta-Learner: LightGBM GBDT** | 36.17 ± 2.30 | 41.08 ± 4.09 | 38.62 ± 2.98 | Non-linear tree ensemble over similarity heads |
| 7 | **All-16 Ensemble (Average)** | 33.97 ± 4.38 | 44.27 ± 2.83 | 39.12 ± 2.92 | Macro mean over all 16 heads |
| 8 | `facenet + wavlm_seg_mean` | 33.56 ± 3.03 | 45.24 ± 2.51 | 39.40 ± 2.07 | Chunk pooled WavLM representation |
| 9 | `facenet + wavlm_full` | 33.73 ± 3.18 | 45.16 ± 2.48 | 39.44 ± 2.17 | Full utterance WavLM representation |
| 10 | **Concatenated Early Fusion** | 34.43 ± 4.66 | 44.56 ± 2.88 | 39.50 ± 3.11 | Full vector concatenation (2048-D face, 1408-D voice) |
| 11 | `arcface_r100 + ecapa_full` | 38.58 ± 4.00 | 45.96 ± 1.04 | 42.27 ± 2.26 | ResNet-100 face with ECAPA |
| 12 | `arcface_r100 + ecapa_seg_mean` | 38.62 ± 3.84 | 45.94 ± 0.84 | 42.28 ± 2.12 | Chunk pooled ECAPA with ResNet-100 |
| 13 | `arcface_buffalo + ecapa_full` | 40.67 ± 3.33 | 45.98 ± 0.70 | 43.32 ± 1.47 | InsightFace Buffalo_L with ECAPA |
| 14 | `arcface_r100 + wavlm_full` | 39.01 ± 4.14 | 47.65 ± 0.89 | 43.33 ± 2.15 | ResNet-100 face with WavLM |
| 15 | `arcface_buffalo + ecapa_seg_mean`| 40.82 ± 3.40 | 45.99 ± 0.84 | 43.40 ± 1.56 | Buffalo_L with chunk ECAPA |
| 16 | `arcface_r100 + wavlm_seg_mean` | 39.04 ± 4.17 | 47.81 ± 0.96 | 43.42 ± 2.20 | ResNet-100 with chunk WavLM |
| 17 | `adaface + wavlm_seg_mean` | 39.59 ± 4.46 | 47.78 ± 1.25 | 43.68 ± 2.15 | AdaFace IR-50 with chunk WavLM |
| 18 | `adaface + ecapa_full` | 40.61 ± 3.74 | 46.80 ± 1.17 | 43.71 ± 1.87 | AdaFace IR-50 with ECAPA |
| 19 | `adaface + wavlm_full` | 39.79 ± 4.24 | 47.81 ± 1.25 | 43.80 ± 1.99 | AdaFace IR-50 with WavLM |
| 20 | `adaface + ecapa_seg_mean` | 40.62 ± 3.64 | 47.09 ± 1.17 | 43.86 ± 1.95 | AdaFace IR-50 with chunk ECAPA |
| 21 | `arcface_buffalo + wavlm_seg_mean`| 40.94 ± 4.20 | 47.80 ± 0.60 | 44.37 ± 2.13 | Buffalo_L with chunk WavLM |
| 22 | `arcface_buffalo + wavlm_full` | 40.99 ± 4.05 | 47.77 ± 0.61 | 44.38 ± 2.04 | Buffalo_L with full WavLM |

---

## 4. Key Scientific Insights

1. **Inception-ResNet-v1 (FaceNet) Dominates Cross-Modal Projection**:
   - `facenet` consistently outperforms all other face backbones by **3.0% to 7.0% lower EER**.
   - While `arcface_r100` and `adaface` are optimized for intra-modal face discrimination, `facenet` learns broader identity-level features that map significantly better onto voice representations.
2. **ECAPA-TDNN Outperforms WavLM for Direct Linear Alignment**:
   - ECAPA achieves 35.96% single-head EER vs WavLM's 39.44%.
   - ECAPA captures speaker timbre and phonetic identity in a compact 192-D manifold, whereas WavLM's 512-D representation benefits from non-linear projection.
3. **Cross-Model Ensembling Yields SOTA CV**:
   - Combining the primary `facenet + ecapa` head with diverse secondary heads (`arcface_r100 + ecapa` and `facenet + wavlm`) brings the overall CV down to **35.55%** (with No-Gender dropping to **30.37%**).
4. **Dev Track Gap (No-Gender vs Gender)**:
   - `val_no_gender` EER (~30.37%) is ~10.36% lower than `val_gender` EER (~40.73%), accurately reflecting the dev set dynamic where gender matching prevents models from relying on simple acoustic/visual sex cues.

---

## 5. Artifacts & Scripts in `nym_v0_1/`

- [`build_cv_splits.py`](file:///f:/FLAG-SP-GC/nym_v0_1/build_cv_splits.py): Builds the 5-fold speaker-disjoint train/val splits.
- [`evaluate_models.py`](file:///f:/FLAG-SP-GC/nym_v0_1/evaluate_models.py): Full 5-fold cross-validation evaluation engine.
- [`generate_dev_predictions.py`](file:///f:/FLAG-SP-GC/nym_v0_1/generate_dev_predictions.py): Generates official dev predictions and builds `submission_v0_1.zip`.
- [`submission_v0_1.zip`](file:///f:/FLAG-SP-GC/nym_v0_1/submission_v0_1.zip): Packaged dev submission archive (55.27 KB).
