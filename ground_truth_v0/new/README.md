# ground-v0 dev estimator (labels m3_k50, 2026-10-31)

Pseudo ground truth for the 4,864 FLAG 2027 dev pairs, made by clustering the dev faces and voices and mapping the
clusters through trial co-occurrence (branch `ground-v0`, code `ground_v0/`, full log `ground_v0/NOTES.md`).
It replaces `ground_truth_estimator/` (the old one, kept as it was) for local dev evaluation.
Estimator, not CodaBench: log its numbers as "estimator, not CodaBench" and never call them leaderboard numbers.

## Use

```bash
python ground_truth_v0/new/evaluate_submission.py <submission.zip|dir>            # CodaBench format (lower = same)
python ground_truth_v0/new/evaluate_submission.py <zip> --polarity similarity     # higher = same
```

Needs numpy, pandas, scipy, scikit-learn. EER is computed as the official scorer does (ROC + brentq).

## Files

| file | content |
|---|---|
| `labels.csv` | pair_id, track, lang, label (1 same person, 0 not), link (1 = linked from both sides, 0.5 = one side, 0 = none) |
| `meta.json` | exact config, encoder checkpoints, labels sha256, positives per cell, back-test summary |
| `backtest.csv` | real CodaBench cells of 13 own submissions vs this estimator (new:) and the old one (old:) |
| `evaluate_submission.py` | standalone evaluator |

labels.csv sha256 `750683d5117c282ae6c3d3dabf612e9bb9b42f3e1f46cb9c33d7b70d86b9094d`. Positives per cell 50.3-50.6%.

## How it was made

Inputs: the dev lists and our frozen pretrained encoder features (`tailor_data/features/challenge`), nothing trained.
No model similarity, no real-identity information and no part of the old labels went into it.

1. Faces: all 4,444 unique dev faces, concatenated L2 embeddings of arcface_r100, adaface_ir101, pe_core_g14 and
   facenet; agglomerative clustering (cosine, average linkage) into 50 clusters (more than the 30 identities on
   purpose: over-segmented clusters are pure).
2. Voices: per list language (English 1,407, Bangla 2,105 unique voices), wespeaker_r293 + redimnet2_b6 +
   vb2_samr100ft + ecapa2, mean-centred per language, the same clustering into 50 clusters each.
3. For each language, a face-cluster x voice-cluster affinity = z(log lift of the trial co-occurrence counts over
   the two lists of that language) + z(gender agreement: |mean face p_male - mean voice p_male|, MiVOLO / audeering).
4. Every face cluster links to its best voice cluster and every voice cluster to its best face cluster; a pair is
   labelled 1 when either link joins its face cluster and its voice cluster.

Reproduce (deterministic, checked 2026-10-31: identical labels from an empty cache):

```bash
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:.
python -m ground_v0.pipe --set dev --name m3_k50 --cfg '{"k_face":50,"k_voice":50,"assign":"both","w_sim":0,"tie":0}'
python -m ground_v0.backtest m3_k50
python -m ground_v0.export m3_k50 '{"k_face":50,"k_voice":50,"assign":"both","w_sim":0,"tie":0}'
```

## Validation

- Mirror bench (`ground_v0/mirror.py`): 5 labelled list sets with the dev structure from 30 bilingual MAV-Celeb
  identities (English + Urdu/Hindi/German as the unheard stand-in). Label error 1.13%, EER of the labels 1.28.
- Back-test against the real CodaBench cells of p013-p026 (13 submissions):

  | | MAE overall | bias | Spearman | MAE ng_en / ng_bn / g_en / g_bn |
  |---|---:|---:|---:|---|
  | this estimator | 0.29 | +0.29 | 0.995 | 0.35 / 0.37 / 0.17 / 0.41 |
  | old estimator | 3.49 | +3.49 | 0.956 | 5.40 / 3.81 / 3.64 / 1.11 |

- p026: 17.06 here (13.65 / 13.94 / 18.85 / 21.78) vs CodaBench 16.82 (13.29 / 13.80 / 18.94 / 21.25).
- The old labels as a submission: 9.14 here; the old purified ground truth scored 9.07 on CodaBench.
- Old vs new labels differ on 9.09% of pairs: old VERIFIED_MATCH 0.99%, VERIFIED_NONMATCH 11.79%, PROTOTYPE_MATCH
  42.2%, PROTOTYPE_NONMATCH 11.1%.

## Limits

- About 1% of the labels are expected to be wrong (mirror floor); gaps under ~0.5 between systems are ties.
- Dev only. Built from the dev lists themselves (clustering + co-occurrence), so it is a local research tool: it never
  goes into a submitted system or its selection rules, and no CodaBench probe is made from it.
