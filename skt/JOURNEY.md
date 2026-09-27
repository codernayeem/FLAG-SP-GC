# FLAG 2027: Shakhoyat (skt) engineering journey

Details per run: `docs/RESULTS.md`. Day logs: `docs/log/`. Rules and state: `CLAUDE.md`.

## Chapter 1: Infrastructure (P00-P02)
- A data index keyed by file sha1 (dev lists keep separate copies of shared files), a replica of the official EER scorer, and a submission writer where the score sign is applied in exactly one place.
- Kaggle tooling: private code, data and feature datasets; job push, pull and resume. The laptop has 7.4 GB RAM, so all training runs on Kaggle.
- Day-1 direction check (SKT-V1): raw distances 39.29 vs negated 60.71, so lower = same person.

## Chapter 2: Features (P03-P04)
- Faces: SCRFD detection plus 5-point alignment, then ArcFace r50/r100, AdaFace IR-101 and insightface gender/age. Fallback rate 0.1-0.6%.
- Voices: Silero VAD with 3 s windows, then WeSpeaker r293/r34, SpeechBrain ECAPA and WavLM-SV.
- Bugs fixed on the way: onnxruntime-gpu 1.30 needs CUDA 13, so ORT silently ran on CPU (pinned 1.26); GPU out-of-memory on 80 s clips (windows are now chunked).

## Chapter 3: Validation protocol v2
- Unseen speakers only, 3 fold seeds pooled, identity bootstrap.
- A degraded-audio proxy for unheard, and a seen-speaker memorisation check.
- A master results table that every run writes into.

## Chapter 4: Training batches 1-6 (Kaggle CPU)
- b1: VGGFace beats ArcFace/AdaFace for cross-modal matching.
- b2: WeSpeaker r293 helps; a linear head is best.
- b3-b4: a gender adversary helps gender lists, so we use per-track systems.
- b5: scoring pipeline.
- b6: fusion of our own heads gives nothing.
- Result: SKT-V2, local 31.26, **dev 32.20** (p003).

## Chapter 5: Next (SKT-V3+)
- **Tier A** (enabled by user decision; the teammate's V3 already uses it): within-list same-modality smoothing, per-list centring, list-cohort S-norm.
- **Team fusion** of SKT-V2 with Nayeem V3/V8 (different architectures, so fusion can help).
- **External identities** (MAV-Celeb v1/v3) and **partial encoder fine-tuning** (VGGFace fc6/fc7, ECAPA head).
- Not used for decisions: the teammate's estimated dev labels (`dev_estimated_ground_truth*`). They are built from our own submissions (circular: V3 estimated 19.5 vs real 31.1) and from face-voice cluster co-occurrence in the test lists (our Tier B).

## Chapter 6: Dev estimator from our best result (2026-09-26)
- `python -m flag.estimator estimate <zip>` / `calibrate` (skt/flag/estimator.py).
- How it works:
  - The labeller is p006 (dev 27.68). In each list, its top 50% of pairs are labelled "match" (dev lists are exactly 50% positive).
  - A candidate's proxy EER is its EER against those labels.
  - A per-cell linear map turns the proxy into real dev EER. It is fitted on 5 scored submissions (p003, p005, N-V1, N-V3, N-V8) plus p006 as the zero-proxy anchor.
- There is no Tier B (each label is one pair's own score) and no manual labels. It is used only to choose what to submit.
- Accuracy:
  - Leave-one-out error, in EER points: ng_en 3.2, ng_bn 3.9, g_en 1.0, g_bn 2.6.
  - Spearman between estimated and real overall: 0.80.
- **Limit: it can never say a candidate beats p006.** It measures disagreement with p006, so p006 is its floor. Use it to rank systems that are far from p006 (e.g. a new single SKT-V5 against SKT-V3), and to catch broken or flipped zips. Do not use it to judge fusions that contain p006's parts (flagged `near_labeller`).
- First estimates:

  | Sub | Estimate | Note |
  |---|---:|---|
  | p004 | 28.88 | near labeller |
  | p007 | 32.13 | SKT-V4 single; worse than local 28.34 suggested |
  | p008 | 27.88 | near labeller; ≈ p006 |

  The real EERs for p007 and p008 will add calibration points.

## Chapter 7: VoxCeleb2 test merged, SKT-V5 training (2026-09-26)
- flag27-vox2test finished: 118 identities, 7,644 pairs, 0 Bengali clips. Merged into vggface_fc7, face_attr, face_quality, wespeaker_r293 plus `_external` (pool5 skipped). Uploaded as private datasets.
- SKT-V5 (winner recipe: shared AAM or CE classifier, input dropout 0.9, fc7 + face_attr + r293) is training on Kaggle T4: kernels flag27-flag27-skt-v5-std (AAM and CE) and flag27-flag27-skt-v5-gen.
- flag27-vox2dev (~6k identities) is still queued. It is the main lever from the research; V5 will be retrained once it lands.
- SKT-V5 results:
  - Std CE: Std-En 23.45, Std-Shift 28.87.
  - Gen AAM: Gen-En 30.09, Gen-Shift 35.32.
  - Compared with SKT-V3 (Std-En 22.89, Std-Shift 26.44; Gen-En 31.04, Gen-Shift 34.47), std is worse and gen is mixed.
  - The estimator puts the composite p010 at 34.4, against p005 (SKT-V3) at 31.6 estimated (29.97 real). **p010 is not to be uploaded.**
  - The new Std-Un and Gen-Un columns (held-out VoxCeleb2 ids, mostly Welsh and English speech) come out at 10-20. They look far easier than Bengali and are not trusted for decisions.
- Ablation job flag27-skt-v5-abl:
  - V3 std config + external identities.
  - The V5 CE config without external identities.
  - It separates "118 extra ids" from "recipe change".
- Ablation result (std lists):
  - V3 + external: Std-En 24.55, Std-Shift 29.70.
  - V5 recipe without external: 23.38 / 26.72.
  - V3 alone: 22.89 / 26.44.
  - **Mixing the 118 VoxCeleb2 ids into training costs 1.7-3.3 points.** The recipe change itself is neutral.
- SKT-V6 (flag27-skt-v6):
  - It follows the FAME'26 winner's schedule instead of mixing: pretrain 20 epochs on v4 + external, then fine-tune 30 epochs on v4 only. Towers and standardisers are kept; the classifier is new.
  - Configs: std at lr 1e-3 and 3e-4, gen at 1e-3.
  - Code: `HeadConfig.pretrain_epochs`, `finetune_lr`, `train._fit_stage(init=...)`; tests in tests/test_pretrain.py.
- p009 (p006 + Nayeem V10 super-blend) got 27.78 on real dev (ng_en 20.83, ng_bn 25.75, g_en 28.31, g_bn 36.24). That ties p006 (27.68). V10 helps ng_en but costs on the gender cells.
- SKT-V6 local results:
  - std_pt (pretrain 20 epochs with external ids, then fine-tune 30 epochs on v4 at lr 1e-3): Std-En 22.37, Std-Shift 25.72. SKT-V3 std: 22.89 / 26.44. The two-stage schedule turns the -1.7/-3.3 loss from mixing into a +0.5/+0.7 gain.
  - Low-lr fine-tune: 22.58 / 26.58.
  - gen_pt is worse (Gen-En 33.55), so gen stays SKT-V3.
- Packages:
  - p011 = V6 std + V3 gen, estimated 31.97 (p005: 31.66, a tie within noise).
  - p012 = p006 with the V6 std swapped in. Its gender cells are identical to p006, so a dev upload isolates the pretraining effect on the no_gender cells.
