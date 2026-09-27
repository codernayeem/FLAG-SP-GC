# FLAG 2027: Master Results Ledger

Tracks all new experiments built under the `nym_v<x>` pipeline.

---

## Benchmark Progression

| Model | Architecture / Method | Raw Proxy Avg | Calibrated Dev Avg | No-Gender En | No-Gender Bn | Gender En | Gender Bn | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **V16 Optimal Transport** | Baseline Reference (Legacy) | 3.23% | 27.70% | 19.64% (real) | 26.46% (real) | 30.14% (real) | 38.96% (real) | Official CodaBench |
| **V20 Mutual Reciprocity** | Legacy Transductive Peak | 1.57% | 27.29% | 18.32% | 25.61% | 28.65% | 36.59% | Archived in `archive_v13_v20` |
| **`nym_v1`** | Multi-Specialist Pairwise Score Matrix | *Pending* | *Pending* | - | - | - | - | Foundations in progress |

---

## Track Definitions
1. `no_gender / English (heard)`: Cross-modal verification where imposter faces/voices can have different genders. Seen English language.
2. `no_gender / Bangla (unheard)`: Cross-modal verification with unconstrained genders. Completely unheard Bengali speech.
3. `gender / English (heard)`: Fine-grained verification where 100% of imposters have the identical gender.
4. `gender / Bangla (unheard)`: The most challenging track: identical gender across all imposter pairs + unheard Bengali speech.
