# SKT-V3: per-track composite + Tier A scoring

- **Change vs SKT-V2:** the scoring pipelines now use Tier A steps, i.e. unlabelled statistics of each list. This was enabled by user decision on 2026-09-26.
  - Standard lists (`configs/std.yaml`): same-modality neighbour smoothing > cosine > list-cohort S-norm > gender-mismatch penalty.
  - Gender lists (`configs/gen.yaml`): per-list centring of the head inputs > neighbour smoothing > cosine.
- **Heads:** unchanged from SKT-V2 (linear head; gender side with a 0.3 gender adversary). VGGFace fc7 + WeSpeaker r293.
- **Local CV** (protocol v2, 3 fold seeds; Bn columns are the degraded-audio proxy):

| | no_gender En | no_gender Bn | gender En | gender Bn | overall |
|---|---:|---:|---:|---:|---:|
| SKT-V2 | 25.31 | 28.32 | 34.36 | 37.05 | 31.26 |
| **SKT-V3** | **22.89** | **26.44** | **31.04** | **34.47** | **28.71** |

- **Submissions:**
  - `submission/submission_v3_tierA.zip` (ledger p005)
  - `submission/submission_v3_team_fusion.zip` (p006): equal-weight per-list rank average of SKT-V3 + Nayeem V3 + Nayeem V8. Nothing was fitted on dev.
- **CodaBench dev:** _ (pending upload)
