# tailor_v11 plan (written 2026-11-03; STARTED 2026-11-03 17:40; DONE 19:29, results in NOTES.md)

USER 2026-11-03 (start): "Start doing things as planned. (May be dont get new giant encoder for now, lets see what we
can be done with existing encoder & insights)". So steps B and D (new giant encoders) are ON HOLD; steps E and F
(below, existing encoders only, built on the flip lesson) are added. Order: 0, A, C, E, F.

Reference: **p031** = p030 + face flip averaging = CodaBench **15.97** (12.30 / 12.94 / 17.92 / 20.71), holdout CV 15.16,
new dev estimator full 16.18 (estimator, not CodaBench). p031 is NOT frozen yet (step 0).
Bar (unchanged): new-estimator full-run gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload
candidate; the holdout-run reading must not contradict it. Every candidate is built and compared WITH flip averaging.
One GPU job at a time, nice; CPU steps may run next to it.

## Lessons from tailor_v8-v10 that set this plan
1. Scaling an encoder the members already use works (PE-Core L -> G: p026; MetaCLIP2 H -> G: p029, -0.35 real); a new
   family does not (SigLIP2-G failed; both giants in one head failed).
2. Fewer, stronger members beat many: dropping the p024-face-set members gave p030 (-0.14 real); beyond 4 seeds and
   beyond the 4 kinds x 2 giant variants nothing is gained.
3. Recent real gains come from the gender lists; within a gender the ranking is mostly age agreement (positives with a
   voice-age miss > 15 y: 62% rejected, tailor_v10 step 1).
4. The confidence-weighted age cue (agecon, p028: 0.18 real on p027) was never combined with the giant members.
5. Fixed transforms with the same models (flip: estimator -0.23, real -0.25) can be read off the full-run estimator;
   the per-seed-half split under-read it.

## Step 0. Freeze p031 (CPU, ~1-2 h, engineering; prerequisite for everything below)
- tv2.system: a `face_flip: true` system option. Frozen members keep their checkpoints; the face features of every
  face encoder block become L2(L2(e(x)) + L2(e(flip x))) (arcface_r100 unchanged), as `tailor_v10/flip_score.py`.
- Flipped embeddings from the cache recipes (`tailor_v10/flip_extract.py` logic) for any face list: dev now, eval
  lists through tv2.evallists (passes facenet, fgen, fgen2, fgen3, fgen4, fgen5 on the mirrored image).
- Freeze `p031_fam8_pg_s6_flip`, verify against `subs/tailor_v10_fam8_pg_s6_flip_full.zip` (<= 1e-6), dev dry run
  through the eval path, tests (flip parity, sign, order). Document in tailor_v2/SYSTEMS.md.

## Step A. p031 + agecon (CPU, ~45 min)
- p028's agecon settings exactly (V, s0 8, a_ng 0.06, a_g 0.075; no re-tuning) on p031's members with flip.
- Rule as above vs p031. Pass -> freeze as candidate (agecon is already supported by tv2.system).

## Step B (STARTED 2026-11-03 by USER "Start B"; DONE 2026-11-04: NEGATIVE, NOTES.md). OpenCLIP ViT-bigG/14 LAION-2B as a third face variant (GPU, ~4.5 h extraction + ~1.5 h members)
- `vit_gigantic_patch14_clip_224.laion2b` (pinned revision, apache-2.0; record in docs/declarations.md), new pass
  fgen7, same r224 recipe as metaclip2_g14. It is the giant of `clip_vith14` (LAION-2B), used in the FaRL members:
  the last "existing encoder -> giant" step left (lesson 1).
- Members g_bg = each g_pemg config with metaclip2_g14 -> bigG (seeds 0-2, holdout + full), flipped embeddings too.
- Families with flip, 3 seeds: fam12_bg (g_peg + g_pemg + g_bg) and fam8_bg (g_bg replaces g_pemg) vs p031's 3-seed
  twin. Pass = gain >= 0.1, CV not worse by > 0.1; then seeds 3-5 and the 6-seed comparison with the usual bar.

## Step C. Better voice-age estimate (CPU, ~2-3 h; runs during step B's extraction)
- Regressor from voice embeddings (current ridge set + ECAPA2 + ReDimNet) to the identity-mean MiVOLO face age, on
  TRAINING identities only (no Bengali; same rule as the current ridge, tv1.attrs.fit_voice_age).
- Rule: held-out clip r must rise by >= 0.02 over 0.85; then agecon with the new voice age on the best system, same bar.

## Step D (ON HOLD, user 2026-11-03; only if B passes and time remains). PE-Lang G or AIMv2-1B as another giant (GPU ~6 h each, low prior).

## Step E. More fixed face views at scoring time (GPU ~1.5 h per view, existing encoders)
- Flip averaging was a fixed per-input transform with the same models and gave 0.25 real. Next views of the loose
  224 image: a centre zoom (crop the middle 85% and resize back, so the face fills more of the frame) and its mirror.
  Each face block = L2 of the sum of the view embeddings (the flip formula with more views). Extraction for the
  14,201 dev + CV faces (tv2.flip with a `view` argument), scoring of the 16 p031 members (CPU), no training.
- Rule: as above vs p031 (full-run estimator reading counts, lesson 5). If it passes, the eval path gets the same views.

## Step F. Flip averaging for the face attribute models (GPU ~10 min, existing models)
- The age and gender cues read MiVOLO and insightface on the original face only. Their estimates on the mirrored face,
  averaged with the original, are a less noisy face age / P(male) (lesson 3: within a gender, ranking is mostly age).
  Same fixed-transform argument as the flip; no new statistics (the voice->face age maps are fitted on training rows,
  which keep the original estimates; a check that the training map is not biased by the averaging comes first).

## Not repeated (closed): member weighting / per-track mixes on CV (step 2: CV and estimator disagree), attribute-
matched negatives (C1, E8), more data / seeds / voice encoders, duration reliability, SigLIP2-G, both giants in one head.

## Output
The final candidate = p031 + whatever passes of A, B, C, frozen with flip; one upload per passing step at most.
