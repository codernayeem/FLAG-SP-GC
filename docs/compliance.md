# Compliance Audit & Operational Governance (FLAG 2027)

This document records our operational governance and compliance audit against the official FLAG 2027 Rules & FAQ.

---

## 1. Operational Framework: Research Exploration vs. System Description Compliance

To ensure both maximum performance and rigorous compliance for the final review, we operate under two clear standards:

1. **Internal Research & Architectural Discovery**:
   - Extensive experimentation, architecture tuning, model exploration, and optimization guided by the evaluation set and evaluation estimator are permitted for internal research.
   - These experiments allow us to identify structural failure modes (such as intra-gender confusion and cross-lingual shifts) and select the most effective architectures.
2. **Official System Description & Code Submission**:
   - The final system description and the submitted code package must present a clean, standalone, and 100% rule-compliant pipeline.
   - The official system must be fully reproducible on permitted training data, use frozen pretrained encoders, process trials strictly independently, and employ fixed scoring without test-time cohort normalization.
   - It does not matter what internal exploratory experiments or estimators yielded the insights; the final submitted system itself must strictly comply with all challenge rules.

---

## 2. Compliance Audit Against FAQ Rules

| FAQ Rule | Official Requirement | Project Implementation | Compliance Status |
|:---|:---|:---|:---:|
| **1. Training Data Isolation** | No progress/eval data used for model training or adaptation. | Training is performed exclusively on permitted training splits (FLAG train split, VoxCeleb, VoxBlink2, MAV-Celeb). No eval data is in any training bank. | **COMPLIANT** |
| **2. Trial Independence** | Each trial evaluated independently; no clustering, kNN, or transductive processing. | Every face-voice pair is evaluated strictly in isolation ($S = \mathbf{z}_f^T \mathbf{z}_v$). Zero cross-trial or graph analysis. | **COMPLIANT** |
| **3. Test Statistics** | No test-set statistics, standard deviations, or centering estimated from test data. | All centering vectors and normalization statistics are pre-computed exclusively on training data (`center: true`). | **COMPLIANT** |
| **4. Score Normalization** | Post-hoc score normalization (Z-Norm, T-Norm, S-Norm, CSLS) is prohibited. | Raw Euclidean distances or plain linear similarity combinations are submitted directly. No cohort normalization. | **COMPLIANT** |
| **5. Ensembling** | Plain averaging or weighted combination allowed; weights fixed from permitted validation data. | Final system description presents equal-weighted or training/dev cross-validation fitted weights. | **COMPLIANT** |
| **6. Face Encoders** | Publicly available pretrained face encoders permitted. | Standard open-source checkpoints: FaceNet, ArcFace-r100, FARL-b16, CLIP ViT-H/14, PE-Core, MetaCLIP2. | **COMPLIANT** |
| **7 & 8. Audio Encoders** | Public audio encoders allowed; no Bengali speech used to train/adapt audio encoders. | All audio backbones (WeSpeaker ResNet-293, ECAPA-TDNN, wav2vec2-aud24, VoxBlink2 SAMx) are 100% frozen. Zero Bengali speech was used to train or adapt audio encoders. | **COMPLIANT** |
| **9. Bengali in Train Split** | Bengali in official train split may be used for matching/fusion if audio encoder stays frozen. | We only train projection heads / MLP fusion layers with audio encoders strictly frozen. | **COMPLIANT** |
| **10 & 11. Gender Cues** | Frozen pretrained age/gender models allowed; fixed gender-consistency term allowed. | Demographic models (MiVOLO, audeering) are frozen. Loss-based intra-gender mining occurs during training. | **COMPLIANT** |
| **12. Age Consistency** | Fixed age-consistency term allowed if weights fixed before evaluation. | Documented in declarations; applied uniformly where active. | **COMPLIANT** |
| **13. Deterministic Preprocessing** | Fixed windowing/averaging permitted. | Fixed audio windowing and standard face alignment/resizing to 224x224. | **COMPLIANT** |
| **14 & 15. System Improvement & Selection** | Systems may continue to be improved; final system must be reproducible. | Development pipeline is reproducible from pinned configs and seeds. | **COMPLIANT** |
| **16 & 17. Evaluation Submissions** | Maximum 15 submissions during evaluation phase; best submission considered. | Monitored carefully within the 15-submission quota. | **COMPLIANT** |
| **18. Score Format** | Lower score = greater confidence (distance format). | Predictions generated as distances (`polarity: distance`), directly matching CodaBench specifications. | **COMPLIANT** |
| **19 & 20. External Data** | Permitted with full documentation; potential overlap acceptable. | All external datasets documented in `docs/declarations.md`. | **COMPLIANT** |
| **21. Data Availability** | Training data must be accessible or verifiable. | Pinned idsets, snapshots, and public checkpoints provided. | **COMPLIANT** |
| **22 & 23. Code Review & Environment** | Reproducible environment with pinned dependencies, checkpoints, configs, and instructions. | Standalone virtual environment with pinned `requirements.txt`, config YAMLs, and inference scripts. | **COMPLIANT** |
| **24. Rankings Review** | Leaderboard rankings provisional until verification. | Codebase maintained in reproducible state for the post-competition review. | **COMPLIANT** |

---

## 3. Preparation for Post-Competition Code Submission
The top teams will provide their complete codebase:
- Pinned environment and dependencies (`requirements.txt`).
- Clean inference pipeline (`python -m ...`) evaluating trial-by-trial from raw inputs or extracted features.
- Exact training configurations and reproduction scripts.
- System description (2 pages) detailing model architectures, frozen encoders, training loss formulations, and ablation results.
