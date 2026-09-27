# FLAG 2027: Master Results Ledger

This ledger records validation and test performance across all iterations of the new `nym` pipeline. All evaluations strictly adhere to 5-fold speaker-disjoint cross-validation and the official 4-track CodaBench protocol.

---

## Benchmark Progression

| Model | Architecture / Method | 5-Fold CV EER | Dev Avg EER | No-Gender En | No-Gender Bn | Gender En | Gender Bn | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **V16 Optimal Transport** | Legacy Reference Baseline | - | 28.80% | 19.64% (real) | 26.46% (real) | 30.14% (real) | 38.96% (real) | Official CodaBench |
| **V20 Mutual Reciprocity** | Legacy Transductive Peak | - | **27.79%** | **18.45% (real)** | **26.03% (real)** | **28.92% (real)** | **37.74% (real)** | **Official CodaBench SOTA** |
| **`nym_v0`** | 7 Modular Specialist Extractions (4 Face + 3 Voice) | N/A | N/A | - | - | - | - | **6 of 7 Extracted & Verified** |
| **`nym_v1`** | Multi-Specialist Pairwise Score Matrix | *Pending* | *Pending* | - | - | - | - | Staged |
| **`nym_v2`** | Deep Pairwise Contrastive Metric Learning | *Pending* | *Pending* | - | - | - | - | Planned |
| **`nym_v3`** | Language-Adversarial Domain Invariance (GRL) | *Pending* | *Pending* | - | - | - | - | Planned |
| **`nym_v4`** | Adaptive Cohort Normalization (AS-Norm) & Ensembling | *Pending* | *Pending* | - | - | - | - | Planned |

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
