# tailor_v13: evaluation phase (started 2026-11-11 17:00)

USER 2026-11-11: download and inspect the eval set, embeddings, a robust eval estimator (no training), score our
systems and close variants, compare, give a couple of eval zips. After the rules check (organiser FAQ: no clustering,
pseudo-labelling or decision rules derived from progress/evaluation data; the final system must not be selected using
evaluation results) the USER chose "Build it, analysis only": the eval estimator is built, kept out of git
(code and labels under `tailor_data/work/ground_eval/`), and it does not choose the upload.

## 1. Eval set (downloaded 2026-11-11 17:00)
- `tailor_data/raw/challenge/eval_download/evaluation_phase.zip` (472 MB, sha256 c9efa2100dc54188fbd9739970a98c1cd966985d9c6f7d46148e5a3af96fc9f9),
  extracted unchanged to `tailor_data/raw/challenge/data/eval_set/evaluation_phase/`. Lists `<track>/<Lang>_valid.txt`
  + organiser features CSVs, as dev.
- Format defect: `gender/English_valid.txt` writes every face as `English_valid/faces 00000.jpg` (space for slash).
  Corrected copy (only that join; ids and order unchanged) in `tailor_data/raw/challenge/data/eval_lists/` (README there,
  media symlinked), registered as source `lists_eval`.
- 2,326 pairs: ng_en 392, ng_bn 802, g_en 416, g_bn 716 (dev 4,864). All wav 16 kHz mono PCM16, all faces 224x224 RGB.
  Durations min 2.0 s, median 4.9-5.3 s, max 41.8 s. Unique voices / pairs 0.772-0.814, unique faces / pairs
  0.959-0.976, max voice reuse 6-8, max face reuse 2 (dev: 0.805-0.831, 0.955-0.975, 5-8). Shared by sha1: English
  gender|no_gender 26 faces / 98 voices, Bangla 49 / 163, no_gender En|Bn 27 faces, gender En|Bn 21 faces, no voice
  across languages. 2,098 unique faces, 1,588 unique voices; none is in train or dev (sha1).
- Embeddings: `python -m tv2.evallists extract eval --system p032_fam8_pg_s6_flip_conf` (log `runs/eval_extract.out`).

## PRE-REGISTERED UPLOAD CHOICE (written 2026-11-11 17:20, before any eval estimator exists)
From dev evidence only (real CodaBench dev results, dev estimator, CV); the eval estimator cannot change it:
- Zip A (primary): **p032_fam8_pg_s6_flip_conf** (best real dev CodaBench 15.74).
- Zip B: **p031_fam8_pg_s6_flip** (dev CodaBench 15.97, second best; same 16 members without the age-cue confidence).
- Every other variant (p030, p029, the tailor_v12 composition changes nor34 / mlpk / emo6 / al618, ...) is scored on eval
  for analysis only. Eval CodaBench feedback, if the phase shows any, may be used for system-level selection among A and
  B only, as the FAQ allows for the progress phase.

## 2. Embeddings (2026-11-11 17:02-17:40, RTX 4070)
All tailor_v0 passes p032 needs (voice, vattr, face, fattr, fgen, fgen2, vgen, vgen3, fgen3, fgen4, fgen5 + finalize,
mirrored faces via tv2.flip, flip check complete) plus vgen2 / vgen4 / vgen5 / vgen6 / vgen7 (`extra_passes.sh`,
`runs/eval_extra.out`) for the analysis variants and the estimator's encoders. 1,588 voices, 2,098 faces, 0 dropped,
0 errors.

## 3. Eval estimator (analysis only; `ground_truth_v0/eval/` README + labels, code `tailor_v13/ground_eval/`, caches `tailor_data/work/ground_eval/`)
Finding that matters for everything after: eval has about 10 identities (10 face clusters of 150-243 faces, 6 m / 4 f
by MiVOLO), dev 30. The dev estimator's fixed K = 50 would mislabel ~14% of pairs at that size (labelled mirrors with
the eval list shape), so the eval estimator uses distance thresholds (face 0.60, voice 0.65) chosen on the real dev
back-test (19 CodaBench results: overall MAE 0.09, mean cell MAE 0.18, vs 0.26 / 0.31 for K 50) and checked on
8-12 identity mirrors (10 ids: label error 1.2%, cell error ~0.6). Expected: gaps under ~0.5 overall are ties; per
list cells are noisier than on dev (half the pairs, a third of the identities). It does not change the upload choice.
- Label check (p032 eval scores x clusters): every identity's true (face cluster, voice cluster) cell dominates the
  trial counts (English 52-114 trials vs single digits elsewhere, Bangla 74-123); English has ~7 speaking identities
  (3 face clusters only appear as negatives), Bangla ~9. Model confusions (e.g. p032 scores face cluster f4 high
  against f10's Bangla voice, 2 trials) are the model's, not the labels'.
- USER 2026-11-11 (after this was built): the repo is never submitted, commit freely; the system description describes
  the system only. The estimator moved into git (`ground_truth_v0/eval/`). Upload choice unchanged (pre-registered).

## 4-5. Systems on eval (2026-11-11 18:35-19:04; `score_all.py`, `runs/compare.csv`, `runs/compare_table.csv`)
Frozen systems scored on dev (`subs/v13_dev/`) and eval (`subs/eval/<system>.zip`); dev estimator values reproduce the
known ones exactly. tailor_v12 near misses frozen as local candidates (`freeze_variants.sh`; p032 scoring and
snapshot): `cand_v13_p032half` (p032 seeds 0-2, their reference), `cand_v13_mlpk`, `cand_v13_emo6`,
`cand_v13_al618`. nor34 cannot be scored: its checkpoints were pruned (only dev scores remain).
Eval = eval estimator (not CodaBench); CV = holdout CV (variants: kfold fold-0 CV, seed 0-2 basis); K5 = 5-fold FLAG.

| system | CV | dev est | dev CodaBench | eval est | eval t65_70 | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **p032** | 15.21 | 15.91 | **15.74** | **22.44** | 22.43 | 18.04 | 13.86 | 29.95 | 27.89 |
| p031 | 15.16 | 16.18 | 15.97 | 23.00 | 22.85 | 18.56 | 14.07 | 31.10 | 28.25 |
| p030 | 15.17 | 16.42 | 16.23 | 22.66 | 22.62 | 18.18 | 13.86 | 30.43 | 28.17 |
| p029 | 15.09 | 16.60 | 16.36 | 23.05 | 22.92 | 19.19 | 14.11 | 30.92 | 27.98 |
| p028 | | 16.70 | 16.53 | 22.62 | 22.61 | 18.56 | 13.86 | 30.43 | 27.61 |
| p027 | 15.22 | 16.95 | 16.71 | 23.36 | 23.22 | 19.19 | 13.82 | 31.88 | 28.53 |
| p026 | 15.30 | 17.06 | 16.82 | 23.59 | 23.54 | 19.07 | 15.35 | 32.06 | 27.89 |
| p025 | 15.44 | 17.08 | 16.95 | 24.25 | 24.08 | 20.71 | 14.11 | 34.30 | 27.89 |
| p024 | 15.64 | 17.50 | 17.24 | 24.25 | 24.24 | 20.71 | 14.36 | 34.78 | 27.15 |
| cand_fam8_peg_g09 | | 16.92 | | 23.30 | 23.22 | 19.19 | 14.07 | 32.06 | 27.89 |
| cand_fam12_peg_pemc_g09 | | 16.86 | | 23.25 | 23.10 | 19.07 | 13.82 | 31.58 | 28.53 |
| cand_v13_p032half | 15.16 | 15.98 | | 22.24 | 22.22 | 17.53 | 13.86 | 30.14 | 27.42 |
| cand_v13_mlpk (K5 19.46) | 14.94 | 16.29 | | 23.41 | 23.28 | 20.71 | 15.08 | 30.43 | 27.42 |
| cand_v13_emo6 (K5 19.33) | 15.09 | 16.69 | | 21.92 | 21.92 | 17.01 | 13.86 | 29.47 | 27.32 |
| cand_v13_al618 (K5 19.09) | 15.03 | 16.77 | | 21.96 | 21.94 | 17.01 | 13.32 | 30.62 | 26.87 |

Reading:
- Eval is much harder than dev: +6.7 overall for p032 (gender lists 28-30 vs 18-20; ng_en 18 vs 12.5; ng_bn 13.9
  vs 12.5, the only cell near dev). Likely cause: ~10 identities (7 speaking English), so the gender-list negatives come
  from 3-5 same-gender people and a few confusable identity pairs dominate.
- System ranking transfers at the overall level: Spearman 0.87 (dev CodaBench vs eval est, 9 submitted systems);
  slope 1.2 (p024 -> p032: dev -1.50, eval -1.81). p032 is the best submitted system on eval too; gaps under ~0.5 are
  ties (p032 vs p030 0.22, vs p028 0.18). Per-cell ranks do NOT transfer (Spearman 0.01-0.67): cells are too noisy at
  10 identities. CV ranks transfer worse (0.59 over 12 systems with CV).
- Age-cue confidence helps on eval as on dev: p032 vs p031 -0.56, p028 vs p027 -0.74. Face flip: p031 vs p030 +0.34
  (dev -0.25): a tie, sign flipped.
- The dev-rejected emotion block (emo6) and extra aud24 layers (al618) read better on eval than their reference
  p032half (-0.32, -0.28; dev +0.71, +0.78): inside the tie band, opposite sign to dev. mlpk worse on both (+1.17 eval).
  Seed half vs 6 seeds (p032half vs p032): 0.20, a measure of seed noise on eval.
- Upload: zip A `subs/eval/p032_fam8_pg_s6_flip_conf.zip`, zip B `subs/eval/p031_fam8_pg_s6_flip.zip` (pre-registered;
  both checked: every pair once, raw list order, finite, lower = same). File names are the dev ones
  (`sub_score_v4_<Lang>_<heard|unheard>.txt`); check the eval phase's expected names before uploading.

## 6. Upload slate (2026-11-11; USER "go")
Selection goes through the eval-phase CodaBench leaderboard (allowed: system-level selection among our own finished
candidates), not through the eval estimator (pseudo-labels from eval data: forbidden by the FAQ). Slate chosen on
dev / overfitting reasoning: `subs/eval/upload/` 1_p032, 2_emo6, 3_al618, 4_wide (`cand_v13_wide` = p032 + emo6 +
al618 members, 32 runs equal mean, `freeze_wide.sh`, dev est 16.43; not read on the eval estimator), 5_p031.
README.txt there has the order. Final = best real CodaBench eval score. Eval estimator plumbing check: its own labels
as a submission give 0.00%, inverted 100.00% (zip writer, order, polarity all correct).
