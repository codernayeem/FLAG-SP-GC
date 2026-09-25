# Local validation (P01)

## Protocol
- **Folds.** 5 folds over the 70 training identities (`StratifiedGroupKFold` on identity, stratified by gender), 14 identities held out per fold. Seeds 0, 1 and 2 are stored in `data/folds.json` for repeated runs.
- **Trial lists.** Built per fold from held-out rows by `flag.validation.pairs.build_list`:
  - Positives: a face that was originally paired with the voice file (same speech segment). Video ids are not recoverable from file names, so "different video" positives are not possible.
  - Standard negatives: a face of another held-out identity.
  - Gender negatives: a face of another held-out identity of the same gender.
  - Voices: a pool of distinct files sized to 0.82 × pairs, with the remainder reusing the pool, matching the dev lists.
  - Faces are drawn without replacement while possible.
  - Positive rate is 0.5. The dev rate is unknown.
- **Unheard conditions.** Std-Un and Gen-Un need a labelled second language (MAV-Celeb v1/v3, P05). Until then they are NaN and `overall` averages the heard columns only.
- **Scorer isolation.** A system is `fit(train_rows) -> scorer`, and a scorer receives one list with `LIST_COLUMNS` only (no labels, identities or gender). The evaluator asserts that no held-out identity is in the training rows.
- **Pooled numbers.** EERs over all folds' trials per condition, with an identity-level bootstrap 95% CI (500 resamples).

## Structure match with dev (structure only, no labels)

| list | pairs | unique voices / pairs | unique faces / pairs | max voice reuse |
|---|---:|---:|---:|---:|
| dev no_gender/English | 1008 | 0.815 | 0.975 | 8 |
| dev no_gender/Bangla | 1406 | 0.831 | 0.966 | 6 |
| dev gender/English | 982 | 0.805 | 0.955 | 7 |
| dev gender/Bangla | 1468 | 0.824 | 0.958 | 5 |
| local fold 0 Std-En | 932 | 0.820 | 0.891 | 4 |
| local fold 0 Gen-En | 932 | 0.820 | 0.888 | 5 |

Local lists reuse faces a little more than dev. A reused voice segment only has a few frames to choose from as its positive face. Local lists have 654 to 1000 pairs and about 14 identities, against about 30 identities on dev.

## FOP baseline, local vs dev (EER %)

| | Std-En | Std-Un | Gen-En | Gen-Un |
|---|---:|---:|---:|---:|
| local pooled [95% CI] | 35.61 [32.6, 38.7] | n/a | 43.30 [40.3, 46.2] | n/a |
| organiser dev | 32.54 | 38.12 | 32.99 | 44.01 |

Per-fold Std-En ranges from 28.4 to 41.5. Fold noise is large, so compare systems on pooled numbers and CIs, and use the repeated-seed folds for final decisions. The Gen-En gap (43.3 local vs 33.0 dev) says our gender-matched negatives are harder than the dev ones, or that the dev gender list has another property we do not reproduce. Revisit this once CodaBench numbers are in the ledger.

FOP runtime is about 8 minutes for 5 folds on CPU (lr 1e-5, 82 epochs). The P06 heads are expected to be under 2 minutes.

## Calibration
`python -m flag.validation.calibration` reports Spearman(local overall, dev overall) once 8 ledger entries have both numbers.
