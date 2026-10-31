# Look-back: tailor_v1-v9 rescored on the new dev estimator (2026-10-31)

USER: numbers and insight only; no submission is picked from this. Every logged run (1,104 with dev predictions) was
rescored on `ground_truth_v0/new/labels.csv` (`python -m ground_v0.lookback`; tables `ground_v0/lookback.csv` (with score cues),
`ground_v0/lookback_fam.csv`). All numbers: estimator, not CodaBench.

## 1. The old estimator, seen from the new one (1,035 runs with both)
| cell | old - new mean | sd | Spearman old~new |
|---|---:|---:|---:|
| ng_en | 4.99 | 0.36 | 0.963 |
| ng_bn | 3.67 | 1.01 | **0.703** |
| g_en | 3.25 | 0.62 | 0.966 |
| g_bn | 0.87 | 1.14 | **0.767** |
| overall | 3.19 | 0.55 | 0.929 |
- It ranked the English cells well and the Bangla cells poorly.
- It compressed gains: new = 1.107 x old - 5.63; old - new is 3.5 on the best systems (new 17-18) and 1.8 on weak
  ones (25-30), so real improvements looked about 10% smaller.
- It had model-type biases (residual vs that line, sd 0.51): fc7 and farl/cliph members under-rated by 1.2-1.5,
  mlp members and ReDimNet voice runs over-rated by 0.5-0.7.
- On differences that matter (new gap > 0.5) it picked the wrong direction in 2-3% of pairs in v2-v5, 13-15% in v7
  and v9 (exactly where decisions were close).
- Holdout CV tracks the new estimator better than the old estimator did: Spearman CV~new 0.863, CV~old 0.821.

## 2. Decisions
Automatic scan (321 probes vs the latest ref before them): new gain >= 0.5 with CV not worse, where the old estimator
had called it a tie or a loss: only PE-Core G (e8g_fadd_g -0.73, fc7 member -1.01; old said +0.28) and v3 l85, both
ADOPTED anyway on CV. No case where the old estimator said "better by > 0.35" and the new one says "worse by >= 0.5".
=> no method was wrongly discarded at probe level.

Checked by hand (new estimator; ref first):
| decision | new | verdict now |
|---|---|---|
| v9 filters vs v9_ref 17.28 | 17.15-17.88 | negative (noise) |
| v9 FLAG-like families vs fam6_e_s2 17.77 | 17.45-17.58 | tie (old: worse) |
| v9 ECAPA2 full fam8_ec / fam16_ec vs p026 17.06 | 17.26 / 17.06 | tie |
| v8 same-segment fam8_seg_full vs p025 17.08 | 17.00 | tie |
| v7 E8 attribute negatives vs ref 17.01 | 17.05-17.63 | negative |
| v7 g_pemc (+MetaCLIP2) vs g_pe, holdout / full | 16.64 vs 17.33 / 16.94 vs 17.15 | weak lead: holdout -0.69, full -0.21, CV +0.12 |
| v7 ReDimNet families vs g_pe | 17.42-17.70 | negative |
| v6 s3 (+9,901 speakers) full vs e_s2 full 17.49 | 17.55 | tie |
| v6 ref + FaRL vs ref 18.36 | 17.68 | -0.68 but CV tie; p024 already has a FaRL member |
| v5 D loss/fusion vs d_ref 17.92 | SigLIP 17.69, ltau 17.64, tau04_dim128 17.62 | ties; SigLIP choice fine |
| v5 age cue on/off (fam6_d1_full) | 17.49 / 18.36 | age cue worth 0.87 (old saw 0.13) |
| v3 cue weights (gender 0.03/0.06/0.09; age 0/0.03/0.06/0.09) | 18.43/18.43/18.33; 18.98/18.54/18.43/18.88 | defaults right |

## 3. Plateau
Every full family since p025 is 16.94-17.26 (p025 17.08, p026 17.06, fam12_peg 16.95, g_pemc 16.94, fam8_seg 17.00,
fam8_trk28 17.01, fam8_ec 17.26). p024 17.49, p021 17.87, p019/p020 18.0. Gaps under ~0.3 are below this estimator's
resolution (~1% label error, 30 dev identities).

## 4. Members specialise by language (p026 member subsets, full; `lookback_fam.csv`)
| members | n | holdout CV | new full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| all 4 kinds (p026) | 8 | 15.30 | 17.06 | 13.65 | 13.94 | 18.85 | 21.78 |
| no mlp | 6 | 15.45 | 16.93 | 12.94 | 14.37 | 18.22 | 22.19 |
| fn_r100_clip + fc7 | 4 | 15.45 | 16.87 | 12.75 | 15.07 | 16.80 | 22.88 |
| no farl | 6 | 15.35 | 17.24 | 14.06 | 13.94 | 18.65 | 22.33 |
fn_r100_clip / fc7 members are strong on English (g_en 16.80), mlp / farl members on Bangla; the mix trades the two
languages, so every subset ties overall. A language switch is forbidden, so this cannot be exploited per list.

## 5. Where the error is
p026 per cell: ng_en 13.65, ng_bn 13.94, g_en 18.85, g_bn 21.78. The gender lists (same-gender negatives) hold 60%
of the error; g_bn is the worst cell in every system.
