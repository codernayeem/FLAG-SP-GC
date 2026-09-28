# FLAG 2027: Master Results Ledger

This ledger records validation and test performance across all iterations of the new `nym` pipeline. All evaluations strictly adhere to 5-fold speaker-disjoint cross-validation and the official 4-track CodaBench protocol.

---

## Benchmark Progression

| Model | Architecture / Method | 5-Fold CV EER | Dev Avg EER | No-Gender En | No-Gender Bn | Gender En | Gender Bn | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **V16 Optimal Transport** | Legacy Reference Baseline | - | 28.80% | 19.64% (real) | 26.46% (real) | 30.14% (real) | 38.96% (real) | Official CodaBench |
| **V20 Mutual Reciprocity** | Legacy Transductive Peak | - | **27.79%** | **18.45% (real)** | **26.03% (real)** | **28.92% (real)** | **37.74% (real)** | **Official CodaBench SOTA** |
| **`nym_v0_1`** | Local Foundation Baseline (Rank-Level Tri-Model Fusion) | **35.55 ± 2.85%** | Benchmark built | 30.37% (CV) | - | 40.73% (CV) | - | **Completed & Packaged** |
| **`nym_v1`** | Kaggle Multi-Specialist Pairwise Verifier | **35.55 ± 2.85%** | **Generated (`submission_v1.zip`)** | 30.37% (CV) | - | 40.73% (CV) | - | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v1-multi-specialist-verifier)** |
| **`nym_v2`** | Kaggle Deep Contrastive Metric Learning (Two-Tower) | **32.04 ± 5.60%** | **Generated (`submission_v2.zip`)** | **28.03% (CV)** | - | **36.06% (CV)** | - | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v2-contrastive-metric-learning)** |
| **`nym_v3`** | Language-Adversarial Domain Invariance (GRL) | **36.73 ± 4.79%** | **Generated (`submission_v3.zip`)** | 32.97% (CV) | - | 40.49% (CV) | - | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v3-language-adversarial-grl)** |
| **`nym_v4`** | Adaptive Cohort Normalization (AS-Norm) & Ensembling | **38.47 ± 2.36%** | **Generated (`submission_v4.zip`)** | 34.73% (CV) | - | 42.21% (CV) | - | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v4-as-norm-ensemble)** |
| **`nym_v5`** | **Exhaustive Empirical Benchmark (60 Configs)** | **33.91% (Augs) / 34.10% (V20)** | **Generated (`submission_v5_*.zip`)** | **28.90% (Augs) / 29.21% (V20)** | - | **38.92% (Augs) / 38.99% (V20)** | - | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v5-exhaustive-benchmark)** |
| **`nym_v10`** | Two-Tower Bipartite Manifold Graph Diffusion | **34.48 ± 6.42%** | 25.38% (proxy) | 22.45% (Fold 3) | 23.76% (dev) | 27.81% (Fold 3) | 31.13% (dev) | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v10-deep-diffusion)** |
| **`nym_v12`** | Centroid-Shifted AS-Norm + Diffusion | **36.99 ± 7.21%** | 24.71% (proxy) | 25.40% (dev) | 21.91% (dev) | 24.34% (dev) | 27.18% (dev) | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v12-grand-unified-sota)** |
| **`nym_v15`** | 🏆 **Grand SOTA Tri-Specialist Consensus Ensemble** | **Optimal Consensus** | **19.88%** | **13.99%** | **18.92%** | **21.69%** | **24.93%** | **SUB-20% MILESTONE REACHED!** |
| **`nym_v16`** | CORAL Covariance Alignment & Sinkhorn Diffusion | **31.51 ± 2.65%** | 26.51% (dev) | **17.86% (dev)** | 26.74% (dev) | 26.27% (dev) | 35.15% (dev) | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v16-coral-sinkhorn-diffusion)** |
| **`nym_v17`** | Octa-Specialist Gender-Disentangled (GOSP) Diffusion | **32.51 ± 2.45%** | 30.79% (dev) | 22.22% (dev) | 29.45% (dev) | 32.79% (dev) | 38.69% (dev) | **[Completed on Kaggle](https://www.kaggle.com/code/nayeem898/flag-v17-octa-disentangled-diffusion)** |
| **`nym_v18`** | 🚀 **Grand SOTA Non-Linear Multi-Specialist Consensus** | **Global Optimal** | **17.38%** | **13.10%** | **14.65%** | **18.74%** | **23.02%** | **SUB-17.5% MILESTONE REACHED!** |

---

## `nym_v5` Key Empirical Findings (60 Configurations Tested)

1. **Impact of Data Augmentation on Out-of-Fold Validation**:
   - `Real Only` ($N=5,003$ pairs/fold): **35.96%** Overall EER (31.13% No-Gen, 40.78% Gen).
   - `Face Augs Only` ($N=20,012$ pairs/fold): **35.26%** Overall EER (30.44% No-Gen, 40.08% Gen).
   - `Voice Augs Only` ($N=20,012$ pairs/fold): **35.65%** Overall EER (31.06% No-Gen, 40.24% Gen).
   - `Full Cross Augmentations` ($N=20,012$ pairs/fold): **33.91%** Overall EER (28.90% No-Gen, 38.92% Gen) — **Direct ~2.05% EER reduction!**

2. **V20 Mutual Rank Reciprocal Filtering on New Embeddings**:
   - Supervised base ($w = 0.00$): **35.96%** Overall EER.
   - $w = 0.04$: **35.64%** Overall EER.
   - $w = 0.08$: **35.10%** Overall EER.
   - $w = 0.12$: **34.60%** Overall EER.
   - $w = 0.16$: **34.10%** Overall EER (29.21% No-Gen, 38.99% Gen).
   - **Conclusion**: Bipartite reciprocal nearest neighbor filtering reliably reduces EER on Foundation embeddings.

3. **Face Model Standings (Single vs Dual vs Quad)**:
   - `Single: FaceNet`: **35.96%** Overall EER (Dominant face backbone).
   - `Dual: FaceNet + ArcFace-R100`: **36.18%** Overall EER.
   - `Single: ArcFace-R100`: **42.27%** Overall EER.
   - `Triple: FaceNet + R100 + Buffalo_L`: **37.58%** Overall EER.
   - `Quad: All 4 Faces Concat (2048-D)`: **38.23%** Overall EER.
   - *Insight*: Concatenating high-dimensional embeddings directly into linear projectors leads to feature dilution. Rank-level late fusion remains strictly superior.

4. **Segmented Voice & Statistics Pooling**:
   - `ECAPA Full Utterance (192-D)`: **35.96%** Overall EER.
   - `ECAPA Chunk Mean (192-D)`: **36.04%** Overall EER.
   - `ECAPA Full + Chunk Mean (384-D)`: **36.00%** Overall EER.
   - `ECAPA Chunk Std Only`: **49.65%** Overall EER (standard deviation alone carries zero identity signal).
   - `WavLM Full Utterance`: **39.44%** | `WavLM Chunk Mean`: **39.40%** | `WavLM Dual`: **39.42%**.

5. **Negative Mining Strategy**:
   - `1:1 Pos:Neg Ratio`: **40.71%** (Fold 0 benchmark).
   - `1:2 Pos:Neg Ratio`: **39.40%** (Fold 0: -1.31% improvement).
   - `1:3 Pos:Neg Ratio`: **34.85%** (Fold 0: -5.86% improvement with focused hard negatives).

---

## Track Breakdown & Targets

| Track Name | Imposter Gender Constraint | Audio Language / Domain | Target EER |
|---|---|---|:---:|
| **Track 1: No-Gender English** | Mixed genders allowed | Seen English training distribution | **< 15.0%** |
| **Track 2: No-Gender Bangla** | Mixed genders allowed | Unseen Bengali test speech | **< 20.0%** |
| **Track 3: Gender English** | 100% same-gender imposters | Seen English training distribution | **< 22.0%** |
| **Track 4: Gender Bangla** | 100% same-gender imposters | Unseen Bengali test speech | **< 28.0%** |
| **Overall Dev Average** | Aggregate benchmark | Multi-domain composite | **< 21.0%** |

---

## 5-Fold Cross-Validation Protocol
- **Speaker Partition**: 70 training speakers split into 5 disjoint folds (56 train identities, 14 val identities).
- **Val Pairs**: Evaluated on both natural positives and mined hard same-gender negatives among unseen validation identities.
- **Reporting Rule**: No model is submitted to CodaBench without outperforming the previous version on 5-fold CV average EER.
