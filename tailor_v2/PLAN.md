# tailor_v2 plan (v2 of the draft, 2026-10-07; for user approval, nothing started)

Inputs: tailor_v1 (`tailor_v1/README.md`, CodaBench p013 = 23.16) and the nayeem_v1 study (`STUDY_nayeem_v1.md`,
CodaBench s08 = 22.47). The two systems are complementary (fixed 0.5/0.5 fusion: estimator 25.6/25.75 -> 24.75).

Targets: milestone M1 = an eval-capable system below 22.47 on CodaBench dev (better than both lines today);
stretch = below 20. Eval lists arrive 11 Nov; the system must be frozen and dry-run by 6 Nov.

## Ground rules
- CLAUDE.md rules unchanged: no Tier A, no Bengali speech in audio-side training, external data declared, estimator via
  its CLI only (never `lib.score_gt` from nayeem_v1), no dev inputs in any training or data-selection decision.
- Local RTX 4070 only, no Kaggle. Heavy jobs one at a time (15 GB RAM), `PYTHONUNBUFFERED=1`, resumable.
- **Eval-capable by construction:** every head saves weights, config and seed, plus its dev scores in one shared
  format (per list, list order) so tailor_v1, tailor_v2 and nayeem heads can be fused and re-scored on eval data.
- **Decisions:** 3 seeds per configuration; adopt a change only if the 3-seed mean improves both local CV and the
  estimator, or improves one by > 0.7 and the other is within noise. Select families, not single heads.
- **CodaBench:** one upload per milestone, always an ensemble; the estimator runs 2-3 points pessimistic and ranks
  close systems unreliably, so CodaBench decides between finalists.

## Phase 0: tv2 code and parity (about 1-1.5 h) -> GATE 0
- `tailor_v2/tv2/`: reuse tv1 data, split, score and estimate. One trainer with both recipes as options:
  pair sampling (same clip / video) or identity sampling; per-source shares and exposure (samples per run); linear or
  MLP towers; InfoNCE or multi-positive SupCon with temperature; hard same-gender identity batches; within-gender term;
  pseudo-gender for external identities; attribute inputs; voice windows. Saves weights and the score file.
- Parity: (a) our `final_single` reproduces 26.2 +- 1 (estimator, 3 seeds); (b) nayeem `t12_e30k` recipe on our
  features (FaceNet + r100 + attributes / r293 + ECAPA + attributes) reproduces 25.7 +- 1.
- GATE 0: both parities pass, else fix the port before any experiment.

## Phase 1: data fixes (about 40 min: about 60 one-minute runs)
Suspected faults in tailor_v1, each worth 1-2 points in nayeem's measurements. Test on both recipes:
- drop MAV-Celeb v2; drop FLAG augmented copies; FLAG share 0.1 / 0.2 / 0.3 instead of identity-uniform (0.8%);
  exposure 0.5M / 1M / 2M samples; VoxBlink2 share 0.1 / 0.2; VoxCeleb1 test as training data vs held out.
- Output: one data configuration used by all later phases.

## Phase 2: recipe x features grid (about 1-1.5 h: 2 seeds to screen, 3 for finalists) -> GATE 2
- Recipes: R1 ours (linear, InfoNCE tau 0.05); R2 nayeem NG (MLP, SupCon 0.2, hard batches 0.3, windows 0.3);
  R3 nayeem G (R2 + within-gender term 0.3, hard batches 0.6).
- Face sets: F1 FaceNet + r100 (theirs); F2 FaceNet + fc7 + CLIP-L (ours); F3 FaceNet + r100 + CLIP-L;
  F4 FaceNet + FaRL + CLIP-H; F5 FaceNet + r100 + fc7 + CLIP-L; each with / without attribute inputs.
  Voice: r293 + ECAPA (+ r34).
- Per-track families: NG track from R1/R2 heads, G track from R1/R3 heads, equal weights, fixed cues.
- GATE 2 (user): which families go forward; one CodaBench upload of the best broad ensemble (expected M1).

## Phase 3: effect analysis to choose fine-tuning targets (about 45 min, overlaps phase 2)
- Data: identity scaling curve (500 / 1k / 2k / 4k / all) and samples per identity, with the phase-2 recipe. Says
  whether more identities (more VoxBlink2) would pay more than fine-tuning.
- Embeddings: leave-one-encoder-out per cell; linear probes per embedding (gender, age, identity, language) against
  per-cell EER; headroom test with per-identity mean embeddings (face side vs voice side clean inputs).
- Gender-cell error analysis on CV (age gap, language, source of failing trials).
- GATE 3 (user): at most two fine-tuning candidates with measured headroom, or skip phase 4.

## Phase 4: targeted light fine-tuning (about 1-3 h, only after GATE 3)
| Candidate | Input available | Cost | Notes |
|---|---|---|---|
| FaceNet (23M) | JPEG dump (resize 224 -> 160, parity check first) | about 20 min per run | cheapest; in every best system |
| CLIP-L / FaRL last block or LoRA | JPEG dump | about 1 h per run | ft0 (4 blocks, lr 1e-5) overfit: go smaller |
| ArcFace r100 | needs aligned 112 crops (new dump, about 2 h CPU) | about 1 h per run | only if probes favour it |
| WeSpeaker r293 / r34 | needs an audio feature dump (large) | hours | only if headroom says the voice side limits |
- Protocol: train the head on frozen features first, then unfreeze; lr 1e-6 to 1e-5; at most one pass over the
  data; early stopping on CV; two variants per candidate. Stop rule: drop the candidate unless it beats its frozen
  twin on both CV and the estimator (3-seed mean).

## Phase 5: final families and fusion (about 1.5-2 h, unattended)
- Retrain locally the nayeem families that carried s08 (their recipes, our features where better) with saved weights,
  so the fused system is eval-capable; fuse with the tailor_v2 families at fixed equal family weights.
- CodaBench upload of the final candidate (expected best).

## Phase 6: eval readiness (about 2-3 h, start by 3 Nov)
- Eval list ingestion, tailor_v0 feature extraction for eval files, frozen manifest, `flag.eval_phase` backend that
  scores from saved weights; dry run that reproduces the dev zip exactly; declarations and 2-page description.

## Order and time
Phase 0 -> 1 -> 2 (GATE 2, CodaBench M1) -> 3 (overlaps 2) -> GATE 3 -> 4 -> 5 -> 6. About 8-12 h of
runtime in total (runs are about 1 min each, measured in tailor_v1); elapsed time is set mainly by the two user gates
and by running heavy jobs one at a time (15 GB RAM).

## Open now (no work needed)
- `subs/fuse_nayeem_s08_tailor_p013_w05.zip` (estimator 24.75) is ready for one CodaBench upload: it measures how
  much the two lines gain together. It is dev-only (s08 heads have no weights); the eval-capable version comes in
  phase 5.
