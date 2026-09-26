# SKT-V4: partial encoder fine-tuning (VGG-Face fc6/fc7) on the standard side

- **Change vs SKT-V3:** the standard-list head fine-tunes VGG-Face fc6/fc7 from cached pool5.
  - Initialised from the organiser weights; the torch port has exact fc7 parity (cosine 0.9999998).
  - Encoder lr 1e-5, plus an L2-SP pull toward the pretrained weights (1e-3).
  - Trained on a Kaggle T4.
  - Scoring unchanged from SKT-V3 (Tier A).
- **Gender lists:** SKT-V3 gender head. Fine-tuning hurt there (Gen-En 33.20 vs 31.04), so it is not used.
- **Local CV** (protocol v2, 3 fold seeds; Bn = degraded-audio proxy):

| | no_gender En | no_gender Bn | gender En | gender Bn | overall |
|---|---:|---:|---:|---:|---:|
| SKT-V3 | 22.89 | 26.44 | 31.04 | 34.47 | 28.71 |
| **SKT-V4** | **22.74** | **25.12** | 31.04 | 34.47 | **28.34** |

- **Submissions:**
  - `submission/submission_v4_finetune.zip` (ledger p007)
  - `submission/submission_v4_team_fusion.zip` (p008): SKT-V4 + Nayeem V3 + V8, equal-weight per-list rank average.
- **CodaBench dev:** _ (pending)
