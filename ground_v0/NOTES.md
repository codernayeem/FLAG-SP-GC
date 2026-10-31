# ground-v0 notes (branch `ground-v0`, USER 2026-10-31)

Local experimental dev-set clustering and face-voice mapping, to build a better dev pseudo ground truth than the old
estimator (`ground_truth_estimator/`, built from clustering plus manual video matching; 9.07 on CodaBench as a
submission). Isolated from the main path (`tests/test_ground_v0.py`). Not done here: CodaBench probe zips, real-identity
lookups, the celebrity-name columns of `ground_truth_v0/old/`. Plan: the 2026-10-31 chat plan, steps 0-7.

Run: `PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:. .venv/bin/python -m ground_v0.<module>`.
Outputs: `tailor_data/work/ground_v0/` (mirror sets, feature caches, `results.csv`, dev pseudo labels, back-tests),
dev zips `subs_ground/gv0_<name>.zip` (local analysis only).

## Bench
- `mirror.py`: 5 labelled mirror list sets. 30 of the 38 bilingual MAV-Celeb identities in the CV holdout (mavv1
  English/Urdu, mavv2 English/Hindi, mavv3 English/German), unseen by the holdout tower models. "English" lists =
  English videos, "Bangla" lists = the other language. Dev structure copied (no labels): pairs per list, 50% positives,
  same-gender negatives on gender lists, per-list voice and face reuse histograms, shared voices per language.
- `backtest.py`: a dev pseudo truth vs the REAL CodaBench cells of our 13 ledger submissions p013-p026 (EER of each
  zip against the pseudo labels; MAE, bias and Spearman vs CodaBench). The old estimator is run on the same zips.

## Pipeline (`pipe.py`)
Faces: one agglomerative clustering (cosine) over all unique dev faces, on arcface_r100 + adaface_ir101 + pe_core_g14 +
facenet. Voices: per language block, mean-centred, wespeaker_r293 + redimnet2_b6 + vb2_samr100ft + ecapa2. Per
language a face-cluster x voice-cluster affinity = z(log co-occurrence lift over the trials) + w_sim z(tower centroid
cosine) + z(gender agreement); assignment; pair score = mapped (0/0.5/1) + tie * tower cosine.

## Results 2026-10-31 (mirror = mean of 5 seeds; EER %)

| name | config | mirror overall | face ARI | voice ARI En/Bn | dev vs old estimator | back-test MAE new / old | rho new / old |
|---|---|---:|---:|---:|---:|---:|---:|
| b0 | K 30/30, average, Hungarian | 8.58 | 0.837 | 0.929 / 0.913 | 14.81 | | |
| | complete linkage | 6.72 | 0.878 | | | | |
| | + face tower features | 5.95 | 0.885 | | | | |
| | K_face 40 | 4.22 | 0.987 | | | | |
| | K_face 40, argmax mapping | 2.18 | 0.987 | | | | |
| m1_k40both | K 40/40, both-direction mapping | **1.08** | 0.987 | 0.947 / 0.963 | 9.44 | 0.61 / 3.49 | 1.000 / 0.956 |
| m2_notower | m1 without any tower signal (w_sim 0, tie 0) | 1.50 | 0.987 | 0.947 / 0.963 | 9.12 | **0.24** / 3.49 | 1.000 / 0.956 |

Back-test per cell (m2_notower, MAE vs CodaBench): ng_en 0.46, ng_bn 0.27, g_en 0.63, g_bn 0.15 (old estimator 5.40,
3.81, 3.64, 1.11). m1 uses the holdout tower model in the labels, so our own systems look 0.6 better than on CodaBench
(bias -0.61); m2 is model-free and nearly unbiased (+0.24). => m2_notower is the new local dev estimator.

Reading: the 0.5-1% EER range on the leaderboard is what this test-set clustering + co-occurrence mapping gives (mirror
1.1-1.5). Over-segmenting (K 40 > 30 identities) and many-to-one mapping matter most; the one-to-one Hungarian step was
the bottleneck of b0.

## Loop 2026-10-31 (rounds r1-r5, logs `tailor_data/work/ground_v0/r*.out`; label_err = % mislabelled mirror pairs)

| round | variant | mirror overall | label_err |
|---|---|---:|---:|
| r1 | both, K 35 / 40 / 50 / 60 / 80x60 | 2.81 / 1.50 / **1.28** / 1.58 / 1.85 | 2.33 / 1.28 / **1.13** / 1.35 / 1.55 |
| r1 | connected components of best links (+refine) | 9.3-31.3 | 5.7-27.9 (chains identities: 12-19 found) |
| r1b | components, mutual links + attach singletons | 2.32-3.16 | 1.59-1.96 |
| r2 | significant cells (count/expected >= tau) direct | 1.68-2.91 | 1.19-1.74 |
| r2 | their transitive closure | 10.0-20.8 | 7.4-13.6 (one false edge merges two people) |
| r3 | identity groups of face clusters (face centroid + co-occurrence profile, k_id 30/33) | 2.21-3.82 | 1.50-2.27 |
| c1 | majority vote of 5 configs | 1.13 | 1.13 (members too alike) |
| r4 | both K 50 + significance filter tau 3 | 1.38 | 0.997 |
| r5 | voice / face encoder sets | 1.25-1.28 | 1.11-1.14 |

Error breakdown (both K 50): 234 of 275 mislabelled pairs are mapping errors between pure clusters, 39 come from a voice
in the wrong cluster, 2 from faces; spread over many identities (top 10 of 150 identity-seed cells hold 23%).
=> the mirror floor of this approach is about 1.1% label error; variants are inside +-0.15.

**m3_k50** (both K 50/50, model-free) on dev: back-test MAE 0.29 (ng_en 0.35, ng_bn 0.37, g_en 0.17, g_bn 0.41),
Spearman 0.995; dev labels differ from m2_notower on 0.66% of pairs, from m1 (tower) on 1.36%. p026 on m3_k50:
13.65 / 13.94 / 18.85 / 21.78 = 17.06 (CodaBench 13.29 / 13.80 / 18.94 / 21.25 = 16.82; old estimator 20.61).
STORED 2026-10-31 as the new local dev estimator: `ground_truth_v0/new/` (labels.csv, meta.json, backtest.csv,
README, standalone `evaluate_submission.py`; `python -m ground_v0.export` writes it). Rebuilt from an empty cache:
identical labels. Old labels as a zip score 9.14 on it (old purified GT: 9.07 on CodaBench); the new labels score 8.86
on the old estimator (same 9.09% disagreement seen from the other side).

Old vs new labels (old file: label + confidence columns only): 9.09% of pairs differ (English 7.69, Bangla 10.06).
By old confidence: VERIFIED_MATCH 2,011 pairs 0.99% differ; VERIFIED_NONMATCH 2,562 pairs 11.79%; PROTOTYPE_MATCH 282
pairs 42.2%; PROTOTYPE_NONMATCH 9 pairs 11.1%. Old positives were reliable; the old errors are mostly true matches it
called non-matches, plus its prototype guesses. 97.5% of the disagreements are the same under m2 and m3.

## Next
- Iterate on the mirror: K selection without the known 30, HDBSCAN / Leiden, EM refinement of low-margin items,
  voice whitening per language; step 7 (VoxBlink2 Bengali speakers) only if Bangla voice clustering limits.
- Disagreement analysis new vs old labels by old confidence (label/confidence columns only).

## Out-of-sample point (2026-10-31): p027
Estimated before upload 16.95, CodaBench 16.71 (error +0.24; cells +0.75 / +0.13 / -0.29 / +0.39). Gap vs p026:
estimated -0.11, real -0.11. First result after the back-test; consistent with MAE 0.29 and difference sd 0.11.
