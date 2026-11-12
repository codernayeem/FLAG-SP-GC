# FLAG 2027 Challenge – Comprehensive Master Rules & FAQ (Merged)

This document merges and synthesizes all official organizer rulings, clarifications, and FAQs provided for the Progress and Evaluation phases of the FLAG 2027 Challenge.

---

## Operational Scope: Experimental Repository vs. Final Submitted System

> **[IMPORTANT] Scope of Strict Evaluation Constraints**:  
> All strict evaluation constraints (including prohibitions on test-set adaptation, parameter estimation, pseudo-labeling, or tuning from test inputs) apply **exclusively to the final submitted system, the official 2-page system description, and the clean submission repository** provided to the organizers for verification.  
> 
> In this **experimental research repository**, teams are permitted to extensively evaluate, benchmark, explore architectures, and tune candidate models using the evaluation set and evaluation estimator to discover winning representations. How the insights were discovered during internal development does not matter; what matters is that the **final submitted system itself, its code, and its description strictly comply** with all challenge rules (trained on permitted data, frozen encoders, trial-by-trial independent inference, fixed scoring, and full reproducibility).

---

## 1. Data Usage, Training & Language Restrictions

### Q1. Can progress or evaluation data be used for training or adaptation?
**No.** Progress and evaluation data must not be used for model training, fine-tuning, adaptation, pseudo-labeling, clustering, calibration, or any supervised or unsupervised procedure that derives parameters, statistics, representations, identities, or decision rules from the test data in the final submitted system.

### Q2. Can Bengali speech data be used to train or fine-tune an audio encoder?
**No.** Bengali speech data must not be used to train, fine-tune, or adapt an audio encoder for the challenge. *(Note: The official training set consists exclusively of English speech (`train_English.txt`), keeping Bengali strictly as an unheard evaluation condition).*

### Q3. Can external datasets or additional pretrained models be used?
**Yes**, provided that their use complies with the challenge rules (including the Bengali audio-data restriction above) and all external datasets, pretrained models, and resources are clearly documented in the system description.

### Q4. What about identity overlap between external datasets and FLAG?
Potential identity overlap in public external datasets is acceptable, provided that participants do not use progress/evaluation data to identify or exploit such overlap.

### Q5. What if external data cannot be provided to the organizers?
For reproducibility and compliance verification, the organizers must be able to access or verify the data used to train the final system. If an external dataset cannot be disclosed or provided to the organizers, it should not be used in the final submitted system.

---

## 2. Pretrained Encoders & Auxiliary Models

### Q6. Can publicly available pretrained audio encoders be used?
**Yes.** Publicly available pretrained audio encoders are permitted. Large-scale public datasets such as VoxCeleb1, VoxCeleb2, VoxBlink2, Common Voice, or similar resources may contain Bengali-speaking individuals; models pretrained on such datasets are allowed, provided that participants do not perform additional training, fine-tune, or adapt using Bengali speech data for FLAG 2027.

### Q7. Can any pretrained face encoder be used?
**Yes.** Participants may use publicly available pretrained face encoders.

### Q8. Can frozen pretrained age/gender models be used?
**Yes.** Publicly available pretrained age/gender models may be used in a fully frozen manner, even if their original public training data may contain Bengali speech. No additional Bengali-based training, fine-tuning, adaptation, or calibration is permitted, and their use must be clearly documented in the system description.

### Q9. Is standard deterministic preprocessing by a pretrained encoder allowed?
**Yes.** Standard deterministic preprocessing that is part of a model's normal inference pipeline is permitted. For example, a frozen audio encoder may divide an audio clip into fixed segments, independently encode them, and average their embeddings. Such deterministic processing is permitted, provided that it does not use information from other test samples or perform test-time adaptation.

---

## 3. Inference, Trial Processing & Scoring Rules

### Q10. Can test samples be processed jointly?
**No.** Each trial must be evaluated independently. Clustering, graph construction, kNN relationships, co-occurrence analysis, transductive inference, or any other cross-trial processing is prohibited. Progress/evaluation samples must not be clustered, grouped, linked, or jointly analyzed to derive identities, co-occurrence statistics, cohort information, pseudo-identities, or decision rules.

### Q11. Can test-set statistics be used for normalization?
**No.** Statistics such as means, standard deviations, cohort statistics, or embedding centering must not be estimated from progress/evaluation data.

### Q12. Is score normalization allowed?
**No.** Post-hoc score normalization or calibration is not permitted. This includes Z-Norm, T-Norm, S-Norm, CSLS-style local scaling, cohort-based normalization, and similar procedures, even when the reference cohort consists exclusively of official training identities. Training data may be used for model development, but it must not be used as a test-time cohort for modifying submitted scores.

### Q13. Are ensemble models allowed?
**Yes.** Plain averaging or a weighted combination of model scores is allowed. Any weights must be selected using permitted training-data validation only and fixed before evaluation.

### Q14. Can gender-consistency information be incorporated into scores?
**Yes.** A fixed gender-consistency term may be used if its parameters are determined using permitted training data only and fixed before test evaluation. For example, a fixed gender-consistency term may be applied to the `no_gender` protocol.

### Q15. Can an age-consistency term be used?
**Yes.** A fixed age-consistency term based on frozen pretrained age predictors is permitted. Its weight must be determined using training-data validation only and fixed before evaluation. It may be used in both tracks.

### Q16. Are test-time augmentation or test-time adaptation allowed?
**Test-time adaptation is not allowed.** Any procedure that modifies model parameters or derives test-set-specific statistics is prohibited. Fixed deterministic preprocessing that is part of a pretrained model's standard inference pipeline remains allowed.

### Q17. What score format should be submitted?
For the current CodaBench implementation:
- **Lower score = greater confidence** that the face and voice belong to the same person.
- Raw Euclidean distances or negative similarity scores can therefore be submitted directly.

---

## 4. Evaluation Phase, Submissions & Leaderboard

### Q18. How many evaluation submissions are allowed?
Each team may submit a maximum of **15 submissions** during the evaluation phase.

### Q19. Which submission will be used for the final ranking?
The **best evaluation-phase submission** from each team will be considered.

### Q20. Can systems continue to be improved during the evaluation phase?
**Yes**, provided that all model development and selection for the final submitted system rely on permitted training/validation data.

### Q21. Can the progress-phase leaderboard be used for system selection?
**Yes.** Teams may use progress-phase leaderboard performance for system-level selection among their already-developed candidate models or checkpoints. However, progress/evaluation data must not be exploited to estimate parameters, calibration values, normalization statistics, or test-specific decision rules in the final submission.

---

## 5. Code Review, Reproducibility & Verification

### Q22. Is Docker/Apptainer required for code submission?
**No.** A container is not mandatory. A reproducible environment with pinned dependencies, checkpoints, configuration files, and clear training and inference instructions is sufficient.

### Q23. What must be included in the system description?
Teams must clearly describe their model architecture, training procedure, pretrained encoders, external datasets, additional resources, scoring strategy, and any auxiliary models used. The description (2 pages in ICASSP format) should make the complete system transparent for compliance review.

### Q24. Will submitted code be reviewed before announcing winners?
**Yes.** The top-ranked teams will be asked to provide their complete codebase, including training and inference pipelines, dependencies, checkpoints, configurations, and reproduction instructions.

### Q25. Are leaderboard rankings immediately final?
**No.** Leaderboard rankings remain provisional until the compliance and reproducibility review is completed. Final winners will be announced only after the organizers are satisfied that the submitted systems comply with the challenge rules and that the results can be reproduced.
