# SKT-V2: per-track composite (VGGFace + WeSpeaker r293)

- **Code:** `skt/flag/` package. Train: `python -m flag.run <config>` (Kaggle CPU via `flag.jobs.run_head`). Combine: `python -m flag.compose --std <run> --gen <run>`. Package: `python -m flag.make_submission`.
- **Features:** organiser VGGFace fc7 (4096-d) + WeSpeaker ResNet-293 LM (256-d, our Kaggle extraction with Silero VAD and 3 s windows).
- **Standard (no_gender) lists** (`configs/std_track_linear_scored.yaml`): linear projections (input dropout 0.9, 192-d), shared identity classifier (CE) + MSE alignment, 30 epochs, mean of the last 5 epochs, 3 final seeds. Scoring: cosine > AS-norm (training-identity cohort) > gender-mismatch penalty.
- **Gender lists** (`configs/gender_track_linear_adv03.yaml`): the same head plus a gender adversary (gradient reversal, weight 0.3), cosine scoring. Gender is useful evidence on standard lists but a shortcut on gender-constrained lists, so each track gets its own system. The track is list metadata, not a label.
- **No Tier A** (no statistics from the test lists).
- **Submission:** `submission/submission_v2_pertrack_composite.zip` (ledger p003).

| | no_gender En | no_gender Bn | gender En | gender Bn | overall |
|---|---:|---:|---:|---:|---:|
| Local CV (protocol v2; Bn = degraded-audio proxy) | 25.31 | 28.32 | 34.36 | 37.05 | 31.26 |
| **CodaBench dev** | **25.99** | **30.58** | **32.18** | **40.05** | **32.20** |
