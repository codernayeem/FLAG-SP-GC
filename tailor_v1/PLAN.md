# tailor_v1 training plan (historical; tailor_v1 closed 2026-10-07, see README.md)

Goal: estimator overall < 20 (best real CodaBench so far: p006 27.68, which used Tier A and is now forbidden).

Rules (CLAUDE.md): no Tier A (organiser FAQ 2026-10-05: no statistic, cohort, normalisation or rule derived from test
inputs; every pair scored independently). No Bengali speech in audio-side training (Bengali-LID clips stay dropped).
External data allowed and must be declared. Every run reports local CV and the estimator side by side.

## Pipeline (`tailor_v1/tv1/`)
- `data`: banks of trainable rows per modality (FLAG train + aug + shift, MAV-Celeb v1/v2/v3, VoxCeleb1 test, VoxCeleb2
  test + dev, VoxBlink2), concatenated L2-normalised encoder blocks, keyed by sha1. Identity gender: FLAG CSV, externals from
  mean predicted p_male (MiVOLO + audeering).
- `split`: validation v3. Held-out ids: 14 FLAG, 38 MAV, 300 VoxCeleb2 dev, 150 VoxBlink2. Cells flag_heard, mav_heard,
  mav_unheard (Urdu/Hindi/German, Bangla proxy), vox_unheard, each x no_gender/gender (same-gender negatives).
  cv_overall = mean(flag_heard ng/g, mav_unheard ng/g).
- `model`/`train`: linear (or MLP) towers to a shared space, AAM classifier shared by both modalities + symmetric InfoNCE,
  B distinct identities per step, per-domain identity sampling weights, optional stages (pretrain -> fine-tune).
- `score`: cosine; optional AS-norm against training identity prototypes (not test data).
- `run`: config -> CV + dev zip + estimator; `results.csv` row; run dir under `runs/` (gitignored).

## Phases (adapted as results come in)
1. Baseline and scale: FLAG-only vs all data.
2. Encoder grid: 6 face x 5 voice, then concatenations and attribute inputs.
3. Data mix and stages: domain weights, pretrain on all then fine-tune on FLAG + MAV, voice language filters.
4. Losses / architecture: AAM vs InfoNCE weights, margin, input dropout, dim, MLP, gender-hard negatives, language adversary,
   window-level voice augmentation, weight averaging.
5. Scoring without test statistics: training-cohort AS-norm, gender-direction removal, per-track systems.
6. Ensembles of diverse systems (fixed weights, no per-list statistics), freeze, eval_phase backend.
