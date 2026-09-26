# SKT-V1: FOP baseline reproduction (day-1 direction check)

- **Code:** `python -m flag.baseline_fop` (`skt/flag/baseline_fop.py`, vendored FOP model in `skt/flag/baselines/fop.py`).
- **Method:** organiser recipe (VGGFace fc7 4096-d + provided ECAPA 192-d, gated fusion, CE + 2*OPL, lr 1e-5, batch 128). No official checkpoint exists, so the epoch count (82) was chosen on 10 held-out train identities, then the model was retrained on all 70.
- **Score:** raw L2 distance between the face and voice embeddings.
- **Submission:** `submission/submission_v1_fop_repro.zip` (ledger p001).
- **CodaBench dev:** overall **39.29** as-is; the same scores negated gave 60.71 (p002). That settled the score direction: lower = same person, so `SCORE_SIGN = -1`.
- **Local:** held-out 10 ids Std 31.71 / Gen 45.81; 5-fold CV Std-En 35.61, Gen-En 43.30.
