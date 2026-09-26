# Dev Set Estimated Ground Truth & Offline Proxy Scorer

This folder contains an **Estimated Ground Truth (Proxy GT)** for the FLAG 2027 Development Set, constructed by combining:
1. **Intra-Modality Biometric Clustering:**
   - Visual identity clustering using **InceptionResnetV1 (512-D)** face representations (sim > 0.82).
   - Vocal speaker clustering using **WavLM (512-D) + ECAPA (192-D)** voice representations (sim > 0.82).
   - Discovered over 250 test pairs sharing identical `(face_cluster, voice_cluster)` co-occurrences.
2. **Cross-Backbone Model Consensus:**
   - Rank-weighted consensus of **V1** (Official Baseline), **V3** (VGGFace + ECAPA 3-seed ensemble), and **V8** (InceptionResnetV1 + DualAudio WavLM/ECAPA).
3. **Exact 50.0% Cardinality Constraint:**
   - Derived from CodaBench's exact evaluation distribution:
     - `no_gender / English`: Exactly **504** targets / 1,008 pairs (50.0%)
     - `no_gender / Bangla`:  Exactly **703** targets / 1,406 pairs (50.0%)
     - `gender / English`:     Exactly **491** targets / 982 pairs (50.0%)
     - `gender / Bangla`:      Exactly **734** targets / 1,468 pairs (50.0%)

---

## Directory Structure

```
dev_estimated_ground_truth/
├── README.md                               # This documentation
├── evaluate_proxy.py                       # Standalone offline scorer (matches eval_submission.py)
├── compare_real_vs_estimated.py            # Verification runner comparing Real vs Estimated
├── generate_estimated_ground_truth.py      # Reproducible generator script
│
├── ground_truth/                           # Official-format ground truth text files (<pair_id> <0 or 1>)
│   ├── no_gender/
│   │   ├── English_test.txt                # 1,008 pairs (504 targets)
│   │   └── Bangla_test.txt                 # 1,406 pairs (703 targets)
│   └── gender/
│       ├── English_test.txt                # 982 pairs (491 targets)
│       └── Bangla_test.txt                 # 1,468 pairs (734 targets)
│
└── manifests/                              # Detailed per-pair confidence and rank logs
    ├── no_gender_English_detailed_gt.csv
    ├── no_gender_Bangla_detailed_gt.csv
    ├── gender_English_detailed_gt.csv
    └── gender_Bangla_detailed_gt.csv
```

---

## How to Evaluate Any Submission Offline

Run `evaluate_proxy.py` pointing to any valid CodaBench submission ZIP file or unzipped directory:

```bash
python dev_estimated_ground_truth/evaluate_proxy.py path/to/submission.zip
```

Output format matches CodaBench's official evaluation report:
```
===========================================================================
 EVALUATING PROXY PERFORMANCE: path/to/submission.zip
===========================================================================

Average EER: 13.03 %

Per-cell EER (%):
    Track Test language Condition  Trials  Targets Estimated EER (%)
no_gender       English     heard    1008      504             10.32
no_gender        Bangla   unheard    1406      703             13.37
   gender       English     heard     982      491             10.59
   gender        Bangla   unheard    1468      734             17.85

Language transfer (heard vs unheard):
    Track heard unheard   gap
no_gender 10.32   13.37 +3.05
   gender 10.59   17.85 +7.26
===========================================================================
```

---

## Real CodaBench EER vs Estimated Proxy EER Comparison

| System Version | Model Architecture | Real CodaBench EER | Estimated Proxy EER | High-Confidence Subset EER (Conf $\ge 0.80$) |
|---|---|:---:|:---:|:---:|
| **V1** | Official Baseline (128-D) | **36.92%** | **17.15%** | 1.29% |
| **V3** | SOTA 3-Seed Ensemble (256-D) | **31.06%** | **13.03%** | 0.00% |
| **V8** | DualAudio + SOTA Face (128-D) | **31.10%** | **17.87%** | 0.43% |

### Key Diagnostic Findings:
1. **Bengali Unheard Superiority:** On `no_gender / Bangla`, V8 achieved **12.38% Proxy EER** beating V3's **13.37%**, perfectly mirroring real CodaBench where V8 beat V3 (**28.59% vs 29.02%**).
2. **English Heard Superiority:** On `no_gender / English`, V3 achieved **10.32% Proxy EER** beating V8's **18.45%**, mirroring real CodaBench (**24.21% vs 25.20%**).
3. **Systematic Compression:** Because the proxy labels were derived from consensus, raw proxy EERs are compressed by ~15-20% relative to CodaBench. To estimate actual CodaBench EER, use the calibration formula:
   $$\text{Predicted CodaBench EER} \approx 0.828 \times \text{Proxy EER} + 19.76\%$$
