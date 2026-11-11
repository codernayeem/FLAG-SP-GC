# Eval-set estimator (tailor_v13, 2026-11-11), ANALYSIS ONLY

USER decision 2026-11-11 after the rules check: "Build it, analysis only". The organiser FAQ forbids clustering /
pseudo-labelling of progress and evaluation data and selecting the final system with evaluation results. So this
estimator was first kept outside git; USER 2026-11-11 later: the repo is never submitted, commit freely. It never enters a submitted system, and never chooses the upload
(the upload choice was fixed from dev evidence before it existed: `tailor_v13/NOTES.md`, "PRE-REGISTERED UPLOAD CHOICE").
Report its numbers as "eval estimator, not CodaBench".

```bash
.venv/bin/python ground_truth_v0/eval/evaluate_submission.py <zip>                       # primary labels
.venv/bin/python ground_truth_v0/eval/evaluate_submission.py <zip> --labels ground_truth_v0/eval/labels_t65_70.csv
```

## Method (code `tailor_v13/ground_eval/est.py`, `make_labels.py`; caches in `tailor_data/work/ground_eval/`; same family as the dev estimator ground-v0 m3_k50)
Inputs: the eval lists (source `lists_eval`) and frozen pretrained features only; no model similarity, nothing trained.
1. Faces: all 2,098 unique eval faces, concat L2 of arcface_r100 + adaface_ir101 + pe_core_g14 + facenet;
   agglomerative clustering (cosine, average linkage) with a DISTANCE THRESHOLD 0.60 (not a fixed K).
2. Voices per list language (English 530, Bangla 1,058), wespeaker_r293 + redimnet2_b6 + vb2_samr100ft + ecapa2,
   mean-centred per language, threshold 0.65.
3. Per language, face-cluster x voice-cluster affinity = z(log co-occurrence lift) + z(gender agreement, MiVOLO /
   audeering); best link in both directions; a pair is positive when either link joins its clusters.

Clusters on eval: 11 face, 17 English voice, 22 Bangla voice clusters. Positives 49.6-50.5% per list.

## Why a threshold and not dev's K = 50
Eval has about 10 identities (10 face clusters of 150-243 faces, 6 male / 4 female by MiVOLO, plus one of 4 faces),
dev 30. A fixed K = 50 over-segments eval 5x: on labelled mirrors with the eval list shape it mislabels 14% of pairs
at 10 identities (22% at 8). A distance threshold adapts to the identity count.

## Validation
Mirror bench (`tailor_v13/ground_eval/bench.py`, `bench.csv`): labelled list sets with the EVAL list shape (pair counts, voice and face
reuse histograms, shared voices per language) from the bilingual MAV-Celeb holdout identities (unseen by the proxy
models), 8 / 10 / 12 identities x 5 seeds (one 8-id seed could not be built) + 12-38 ids x 3 seeds, and the 5 dev-shape
mirrors. Accuracy = label error and |EER(system, pseudo) - EER(system, true)| for 4 proxy systems (p026 holdout towers,
half of them, towers + gender, gender only).

| rule | real dev back-test (19 CodaBench results) overall MAE / mean cell MAE / min rho | eval-shape mirror 10 ids: label err / cell MAE / tower bias | 12 ids | 8 ids (one bad seed) |
|---|---|---|---|---|
| K 50 (dev estimator) | 0.26 / 0.31 / 0.982 | 14.0 / 9.29 / +11.0 | 11.6 / 5.39 | 22.1 / 14.0 |
| **t60_65 (PRIMARY)** | **0.09 / 0.18 / 0.994** | 1.23 / 0.64 / +0.20 | 1.78 / 0.70 | 4.17 / 2.04 |
| t65_70 | 0.22 / 0.33 / 0.987 | 1.12 / 0.58 / +0.08 | 0.96 / 0.34 | 3.83 / 1.93 |
| t60_65_a5 (absorb clusters < 5) | 0.21 / 0.27 / 0.966 | 0.88 / 0.61 / -0.15 | 1.37 / 0.62 | 3.77 / 1.80 |

The real dev back-test is the FLAG domain (cosine spreads differ from MAV-Celeb), so it chooses the thresholds;
mirrors check that the rule survives 8-12 identities. Primary vs t65_70 labels on eval: 0.17% of pairs differ; vs
t60_65_a5: 1.76% (it merges English voice clusters to 7 and gives 53-55% positives on English lists: rejected).

Expected accuracy on eval: about 1.2% label error, cell errors about +-0.6 (lists are half the dev size with a third of
the identities), small positive bias (+0.2: label noise makes systems look worse). Gaps under ~0.5 overall are ties.

## Files
`labels.csv` (primary, sha256 in meta.json), `labels_t65_70.csv`, `labels_t60_65_a5.csv`, `meta.json`,
`evaluate_submission.py` (copy of the dev estimator's evaluator; reads `<track>/sub_score_v4_<Lang>_<cond>.txt`).
