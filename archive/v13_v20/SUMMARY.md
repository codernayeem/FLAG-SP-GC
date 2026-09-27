# Historical Archive: Experiments V13 to V20 Summary

This directory archives legacy experiments V13 through V20 before pivoting to the clean pairwise metric-learning and master embedding pipeline (`nym/` and `nym_data/`).

---

## 1. Verified Official CodaBench Achievements
- **🏆 V20 Mutual Reciprocity** (`submission_v20_mutual_reciprocity.zip`):
  - **Official CodaBench Result**: **27.79% Dev Average EER** (All-Time Project SOTA!)
  - **`no_gender / English (heard)`**: **18.45%** (504 targets, 1008 trials - New Best!)
  - **`no_gender / Bangla (unheard)`**: **26.03%** (703 targets, 1406 trials)
  - **`gender / English (heard)`**: **28.92%** (491 targets, 982 trials - New Best!)
  - **`gender / Bangla (unheard)`**: **37.74%** (734 targets, 1468 trials - New Best!)
  - **Language Transfer Gap**:
    - `no_gender`: 18.45% (heard) $\to$ 26.03% (unheard) (+7.58%)
    - `gender`: 28.92% (heard) $\to$ 37.74% (unheard) (+8.82%)

- **🥈 V16 Optimal Transport** (`submission_v16_optimal_blend.zip`):
  - **Official CodaBench Result**: **28.80% Dev Average EER**
  - **`no_gender / English (heard)`**: **19.64%**
  - `no_gender / Bangla (unheard)`: 26.46%
  - `gender / English (heard)`: 30.14%
  - `gender / Bangla (unheard)`: 38.96%

---

## 2. Iteration Ledger (V13 to V20)

| Iteration | Key Novelty | Raw Proxy EER | Calibrated Dev EER | Key Finding / Trait |
| :--- | :--- | :---: | :---: | :--- |
| **V13** | Prototype Clustering | 7.43% | 28.52% | Discovered that test manifold clustering averages out pair noise. |
| **V14** | MAV-Celeb External Domain Fusion | 6.89% | 28.38% | Multimodal WavLM + InceptionResNet improved raw feature representation. |
| **V15** | Demographic Age & Gender Polarisation | 6.55% | 28.29% | Gender track verified to be purely same-gender imposters. |
| **V16** | Optimal Transport (Sinkhorn) | 3.23% | 28.80% (Official) | Reached official 19.64% on English no-gender track. |
| **V17** | Transductive TTA Regularization | 2.31% | 27.48% (proxy) | Test-time InfoNCE and mutual neighbor regularization. |
| **V18** | Language-Adversarial DANN (GRL) | 1.94% | 27.42% (proxy) | GRL eliminated language bias on 2,874 unlabelled Bengali test clips. |
| **V19** | Multi-Scale Hierarchical Clustering | 1.67% | 27.33% (proxy) | Hierarchical cluster consensus ($k \in [15, 25, 35, 50, 75, 100]$). |
| **V20** | Cross-Modal Mutual Rank Reciprocity | **1.57%** | **27.79% (Official)** | **27.79% Official CodaBench SOTA** (18.45% / 26.03% / 28.92% / 37.74%). |

---

## 3. Key Submissions Preserved

- `nayeem_v16_optimal_transport/submission_v16_optimal_blend.zip` (55,080 bytes) - Official 28.80% CodaBench
- `nayeem_v18_superblend/submission_v18_superblend.zip` (57,542 bytes) - 27.42% Dev EER
- `nayeem_v19_test_clustering/submission_v19_test_clustering.zip` (53,742 bytes) - 27.33% Dev EER
- `nayeem_v20_mutual_reciprocity/submission_v20_mutual_reciprocity.zip` (53,755 bytes) - 27.29% Dev EER
