# Study: nayeem_v1 (teammate's sub20 push) vs tailor_v1, 2026-10-07

Source: `nayeem_sub20_transfer_2026-10-08.zip`, imported as `nayeem_v1/` (code, notes, 297 cached dev-score files,
11 submission zips). Read: README, NOTES (lab notebook), IMPACT, `tailor/th.py`, `fam.py`, `final.py`, configs, results.

## 1. Where both stand (CodaBench dev; estimator in brackets, not CodaBench)

| System | NG-En | NG-Bn | G-En | G-Bn | overall |
|---|---:|---:|---:|---:|---:|
| nayeem s02 (10 MLP heads, small data) | 21.03 | 20.48 | 31.98 | 31.61 | 26.27 (27.61) |
| nayeem s04 (per-track families, hand-picked) | 20.24 | 18.07 | 27.49 | 29.29 | 23.77 (25.70) |
| nayeem s05 (broader families) | 20.24 | 17.21 | 26.88 | 28.34 | 23.17 (25.87) |
| nayeem s06 (all families, NG 58 / G 48 heads) | 19.84 | 16.79 | 26.48 | 26.98 | 22.52 (25.70) |
| nayeem s07 (b1 + hard-batch families) | 20.04 | 17.35 | 26.88 | 27.25 | 22.88 (25.70) |
| **nayeem s08** (s06 + seed re-runs, 64 / 52 heads) | | | | | **22.47** (25.59) |
| **tailor_v1 p013** (2 linear heads, CLIP/fc7 faces) | 20.04 | 17.92 | 26.07 | 28.61 | **23.16** (25.75) |
| fusion s08 + p013, fixed 0.5 / 0.5, not uploaded | | | | | (24.75) |

- Both find the estimator 2-3 points pessimistic, mostly on NG-En (about 5 points), and that it ranks close systems
  unreliably (s04 vs s05 reversed; s06 vs s07 tied on the estimator, 0.36 apart on CodaBench).
- Our 2 heads reach 23.16, near their 116-head ensemble (22.47). The fusion of both gains 1.0 on the estimator
  (per-list correlation of the two systems 0.81-0.88), largest on G-Bn (28.5 -> 26.7): the two are complementary.

## 2. How the two systems differ

| Aspect | nayeem_v1 | tailor_v1 |
|---|---|---|
| Face features | FaceNet + ArcFace r100 (+ FLAG-only VGG fc7 in b1) + age/gender attributes | FaceNet + CLIP ViT-L (or SENet) / FaceNet + fc7 (fc7 and CLIP on all sources) |
| Voice features | WeSpeaker r293 + ECAPA + attributes | WeSpeaker r293 + ECAPA + r34 |
| Head | MLP (1024, BN, GELU, dropout 0.6, input dropout 0.5), dim 256/128 | linear, input dropout 0.7, dim 256 |
| Loss | multi-positive SupCon, temp 0.2; + within-gender SupCon (G track) | symmetric InfoNCE, tau 0.05, one pair per identity |
| Sampling | (face, voice) pairs from the same clip/video; per-source shares, FLAG 0.2-0.3 | random face and voice of an identity; identity-uniform, FLAG = 0.8% of samples |
| Exposure | 15 epochs x 30-50k pairs (about 1-1.5k steps) | 4,000 steps x 512 (about 2M samples) |
| Hard examples | hard batches: anchor + nearest same-gender identities (0.3 NG, 0.6 G) | none |
| Data | FLAG, MAV v1/v3, VoxCeleb2 dev/test, VoxBlink2; MAV v2 and FLAG aug copies dropped (hurt) | same plus MAV v2, VoxCeleb1 test and FLAG aug copies |
| Gender | pseudo-gender for external pairs (MiVOLO + audeering, kept if p < 0.2 or > 0.8) | identity gender from the same predictors (mean) |
| Scoring | mean of heads per track, + 0.03 gender agreement (NG) | + degender (G), gender 0.03 (NG), age agreement 0.06 |
| Ensemble | broad per-track families (NG 64, G 52 heads) | 2 heads |
| Held-out check | VoxCeleb1 test (same-gender negatives) | CV v3 (FLAG, MAV, VoxCeleb2, VoxBlink2 held-out ids) |
| Compute | Kaggle, about 50 s per head | local RTX 4070, about 1 min per head |

## 3. Their measured effects that we have not tested (IMPACT.md; estimator deltas, 3-5 seeds)

| Finding | Effect | Relevance for us |
|---|---|---|
| MAV-Celeb v2 (Hindi/English) in training | +2.0 (NG-En +3.8, G-En +2.9) | we train on it: test removing it first |
| FLAG augmented copies | +0.9 to +1.5 | we use them (`aug: true`): test off |
| Less exposure (50k vs 200k pairs/epoch) | -1.0 | we never varied FLAG exposure; FLAG share is 0.8% for us |
| FLAG share 0.1-0.3 (removing FLAG +0.9) | keep FLAG at a low share | we sample identity-uniformly: test explicit shares |
| Hard same-gender identity batches | -1.0; held-out VoxCeleb1 EER 25 -> 21 | new for us |
| Within-gender SupCon term (G track) | G cells -1 to -2, NG cells worse | per-track heads, new for us |
| ArcFace r100 with FaceNet at 6k identities | -2.4 vs fc7 (their fc7 was FLAG-only) | we tested r100 only alone or with FaceNet+SENet |
| VoxBlink2 0.1 share | -0.7 to -1.1 | we use it (identity-uniform, so a large share) |
| Attributes (age, gender) as inputs | about -0.7 to -1 | we use them only as score cues (similar size) |
| WavLM, language-ID inputs | worse | same as ours |

## 4. What we found that they have not used
- Image-text face encoders (CLIP ViT-L/H, FaRL): about -2 vs FaceNet-only heads; their notes list CLIP only as an
  abandoned slow re-extraction.
- VGG fc7 on all sources (they had it on FLAG only and concluded it hurts with VoxCeleb2-dev present).
- Age agreement cue on all tracks; gender-direction removal on gender lists.
- Fine-tuning CLIP ViT-L (last 4 blocks) on 694k faces: CV flat, estimator worse (overfits the training identities).

## 5. Risks and cautions found in the study
- **Eval phase:** their heads saved dev scores only, never weights, and the b1 family uses "master" features that
  exist only for FLAG/MAV/VoxCeleb2-test. No nayeem head can score the eval lists (11 Nov) without retraining, so
  s08 and the fusion are dev-only until the heads are retrained here with saved weights.
- **Leakage:** their audit (report only) found 10.7% of dev faces with an external neighbour at ArcFace cos > 0.6
  (FLAG train reference 5.4%), concentrated in VoxCeleb2-dev parts 3 and 4. Part of the VoxCeleb2-dev gain on dev may
  not carry over to eval. We must not use dev inputs to filter training data (organiser rule), so we can only weight
  held-out CV more when choosing.
- **Selection bias:** 30 dev identities, about 9% label noise in the estimator, seed noise 0.5-1 point per head. Their
  rule: select families, not heads; broad ensembles won every CodaBench comparison.
- **Rules:** their `final.py`, `run.py --eval` and `tailor/evalpull.py` read the estimator's label file through
  `lib.score_gt`; we never run them. Their score files and zips are fine to reuse via the estimator CLI.

## 6. Conclusions for tailor_v2
1. The cheapest large step is combining the two lines: their training recipe (shares, low exposure, hard batches,
   within-gender G track, cleaner data) on our features (CLIP / FaRL / fc7 alongside FaceNet + r100).
2. Our data setup has three suspected faults that each cost about 1-2 points in their measurements (MAV v2, FLAG aug,
   FLAG exposure/share): test them first, they are 1-minute runs.
3. Broad per-track family ensembles are the unit of selection; every head must save weights and its config so the
   final ensemble can score the eval lists.
4. Encoder fine-tuning comes after the above and only for the encoder the effect analysis points to; their notes
   name VGG fc7 on VoxCeleb2-dev (we already have it) and fine-tuning as the next step.
