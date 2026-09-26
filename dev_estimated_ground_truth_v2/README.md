# Dev Set Estimated Ground Truth V2 (Cluster-Pair Average Formulation)

This folder implements the **Cluster-Pair Average Formulation** for Development Set ground-truth estimation.

---

## 1. Methodology: How V2 Works

Instead of classifying individual noisy face-voice pairs independently, **V2 leverages macro-level cluster statistics**:

1. **Intra-Modality 30-Speaker Clustering:**
   - Visual faces are clustered into 30 identity clusters $F_1, F_2, \dots, F_{30}$ using InceptionResnetV1 (512-D) and VGGFace (4096-D).
   - Vocal utterances are clustered into 30 identity clusters $V_1, V_2, \dots, V_{30}$ using WavLM (512-D) and ECAPA (192-D).
2. **Observed Cluster-Pair Aggregation:**
   - Out of the 900 theoretical combinations ($30 \times 30$), only ~130 to 200 cluster pairs $(F_a, V_b)$ actually appear in the test set.
   - For every observed cluster pair $(F_a, V_b)$, we compute the **average cross-modal match score** across all test trials belonging to that group:
     $$\bar{S}(F_a, V_b) = \frac{1}{|(F_a, V_b)|} \sum_{i \in (F_a, V_b)} \text{Score}(f_i, v_i)$$
3. **Statistical Noise Averaging:**
   - By averaging over all photos and voice clips of that cluster pair, individual image lighting noise or acoustic background noise is cancelled out.
4. **Exact 50.0% Cardinality Selection:**
   - The cluster pairs with the strongest average matches accumulate pairs until strictly the top 50% pairs are selected as targets ($y = 1$) and the remaining 50% as non-targets ($y = 0$).

---

## 2. Directory Structure

```
dev_estimated_ground_truth_v2/
├── README.md                               # This documentation
├── evaluate_proxy.py                       # Standalone offline scorer
├── compare_real_vs_estimated.py            # Automated runner comparing Real vs V2 Estimated
├── generate_v2.py                          # Reproducible V2 generator script
│
├── ground_truth/                           # Official-format ground truth text files (<pair_id> <0 or 1>)
│   ├── no_gender/
│   │   ├── English_test.txt                # 1,008 pairs (504 targets)
│   │   └── Bangla_test.txt                 # 1,406 pairs (703 targets)
│   └── gender/
│       ├── English_test.txt                # 982 pairs (491 targets)
│       └── Bangla_test.txt                 # 1,468 pairs (734 targets)
│
└── manifests/                              # Detailed per-pair cluster mappings and ranks
    ├── no_gender_English_detailed_gt.csv
    ├── no_gender_Bangla_detailed_gt.csv
    ├── gender_English_detailed_gt.csv
    └── gender_Bangla_detailed_gt.csv
```

---

## 3. Real CodaBench vs V2 Estimated Proxy Comparison

| System Version | Model Name | Real CodaBench Avg EER | V2 Estimated Avg EER | Real vs V2 Delta |
|---|---|:---:|:---:|:---:|
| **V1** | Official Baseline | **36.92%** | **24.39%** | -12.53% |
| **V3** | SOTA 3-Seed Ensemble | **31.06%** | **19.53%** | -11.53% |
| **V8** | DualAudio + SOTA Face | **31.10%** | **27.72%** | **-3.38% (High Fidelity!)** |

### Per-Cell Breakdown for V8:
* `no_gender / English`: Real = **25.20%** vs V2 Est = **23.21%** (**Only 1.99% difference!**)
* `gender / English`: Real = **31.77%** vs V2 Est = **34.22%** (**Only 2.45% difference!**)
* `gender / Bangla`: Real = **38.83%** vs V2 Est = **33.38%** (5.45% difference)
* `no_gender / Bangla`: Real = **28.59%** vs V2 Est = **20.06%**

---

## 4. How to Run

```bash
# Evaluate any submission file with V2 ground truth:
python dev_estimated_ground_truth_v2/evaluate_proxy.py path/to/submission.zip
```
