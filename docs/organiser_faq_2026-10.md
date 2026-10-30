# FLAG 2027 – Rules & FAQ (organisers; relayed by the user 2026-10-25, copied unchanged)

**Can progress or evaluation data be used for training or adaptation?**
No. Progress/evaluation data must not be used for model training, fine-tuning, adaptation, pseudo-labeling, clustering, calibration, or any supervised or unsupervised procedure that derives parameters, statistics, representations, identities, or decision rules from the test data.

**Can Bengali speech data be used to train or fine-tune an audio encoder?**
No. Bengali speech data must not be used to train, fine-tune, or adapt an audio encoder for the challenge.

**Can publicly available pretrained audio encoders be used?**
Yes. Publicly available pretrained audio encoders are permitted. We acknowledge that large-scale datasets such as VoxCeleb1, VoxCeleb2, VoxBlink2, Common Voice, or similar resources may contain Bengali-speaking individuals. Models pretrained on such datasets are allowed, provided that participants do not perform additional training, fine-tuning, or adaptation using Bengali speech data for FLAG 2027.

**Can frozen pretrained age/gender models be used?**
Yes. Publicly available pretrained age/gender models may be used in a fully frozen manner, even if their original public training data may contain Bengali speech. No additional Bengali-based training, fine-tuning, adaptation, or calibration is permitted. Their use must be clearly documented in the system description.

**Can predicted gender information be incorporated into the matching score?**
Yes, provided that the gender prediction model is permitted under the above rules and the scoring formulation is fixed before test evaluation. For example, a fixed gender-consistency term may be incorporated into no_gender trial scores. The method must not derive parameters or statistics from the progress/evaluation data.

**Can any pretrained face encoder be used?**
Yes. Participants may use publicly available pretrained face encoders.

**Can external datasets or additional pretrained models be used?**
Yes, subject to the Bengali audio-data restriction above. All external datasets, pretrained models, additional resources, and their roles in the system must be clearly documented in the system description.

**Is cohort-based score normalization allowed if the cohort comes only from the official training data?**
No. Post-hoc score normalization or calibration is not permitted. This includes Z-Norm, T-Norm, S-Norm, CSLS-style local scaling, cohort-based normalization, and similar procedures, even when the reference cohort consists exclusively of official training identities. Training data may be used for model development, but it must not be used as a test-time cohort for modifying submitted scores.

**Can test faces and voices be clustered separately and their co-occurrence in the trial list be used for scoring?**
No. Cross-trial or test-set-level processing is prohibited. Progress/evaluation samples must not be clustered, grouped, linked, or jointly analyzed to derive identities, co-occurrence statistics, cohort information, pseudo-identities, or other quantities used to generate or modify scores. Each trial must be evaluated independently of other progress/evaluation trials.

**Is standard deterministic preprocessing by a pretrained encoder allowed?**
Yes. Standard preprocessing that forms part of a model's normal inference pipeline is permitted. For example, a frozen audio encoder may divide a clip into fixed sub-segments, independently encode them, and average their embeddings. Such deterministic processing is not considered test-time augmentation, provided that it does not use information from other test samples or perform test-time adaptation.

**Can the progress-phase leaderboard be used to select among our own candidate systems?**
Yes. Teams may use progress-phase leaderboard performance for system-level selection among their own candidate models or checkpoints. However, progress data must not be used to derive model parameters, normalization statistics, calibration parameters, pseudo-labels, cohorts, or similar quantities. The final evaluation system must not be iteratively tuned or selected using final evaluation results.

**Can parameters or scoring weights be tuned based on repeated leaderboard submissions?**
Leaderboard results may be used to compare already-developed candidate systems, but the progress/evaluation data must not be exploited to estimate parameters, calibration values, normalization statistics, or test-specific decision rules. Please clearly distinguish system selection from test-set-driven parameter optimization.

**Are test-time augmentation or test-time adaptation allowed?**
Test-time adaptation is not allowed. Any procedure that modifies model parameters or derives test-set-specific statistics is prohibited. Fixed deterministic preprocessing that is part of a pretrained model's standard inference pipeline remains allowed.

**What must be included in the system description?**
Teams must clearly describe their model architecture, training procedure, pretrained encoders, external datasets, additional resources, scoring strategy, and any auxiliary models used. The submitted description should make the complete system sufficiently transparent for compliance review.

**Will code be reviewed before announcing the winners?**
Yes. After the evaluation phase, the top five teams will be invited to submit their complete codebase. The submitted code must contain a fully encapsulated and reproducible training and testing/inference pipeline, together with the required configurations, dependencies, checkpoints, and instructions.

**Are leaderboard positions immediately considered final?**
No. Final leaderboard positions are provisional until the compliance and reproducibility review is completed. The organizers will review the system descriptions and code of the top-ranked teams. Winners will be announced only after we are satisfied that the systems comply with the challenge rules and that the submitted results can be reproduced. A submission that cannot be reproduced or violates the challenge rules may be disqualified, after which the ranking will be updated accordingly.

**What should I do if an earlier submission used a prohibited procedure?**
Please remove any non-compliant submission from CodaBench and ensure that all subsequent submissions follow the clarified rules.
