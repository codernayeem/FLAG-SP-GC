# tailor_v10: the gender track (2026-10-31, USER: "GO forward (keep mids that, now we are in training step, so
organizer rules applies)")

Why: p027 (CodaBench 16.71: ng_en 12.70, ng_bn 13.66, g_en 18.94, g_bn 21.53) has 60% of its error on the gender lists
(same-gender negatives), and the gains since p024 came from the no_gender lists.
Reference: p027 = holdout CV 15.22 / new dev estimator full 16.95 / CodaBench 16.71. Selection bar (USER 2026-10-31):
new-estimator (full) gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload candidate.
Organiser rules hold for every step: dev/eval inputs only pass through fixed models and training-only statistics,
each pair scored on its own; no score term depends on list language (only the track may switch a term).

Dropped before starting: a gender-track model trained with same-gender negatives. tailor_v7 E8 already ran it on the
current features (w_wg 0.3, attribute-matched negatives, attribute batches): on the gender cells alone (new estimator)
the gender mean is 20.11-21.20 vs 20.17 for its reference. No effect, so not repeated.

## Step 1. Error analysis on holdout CV (`errors.py`, `runs/errors.out`; CV trials only, no dev inputs)
EER per CV cell, p027 vs member kinds (6 members each) and encoder tags (8 each):
| cell | p027 | fn_r100_clip | fn_r100_fc7 | mlp | farl_cliph | e_s2 | g_peg | g_pemc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| flag_heard/gender | 17.77 | 17.77 | 18.36 | 18.84 | 20.14 | 17.89 | 17.77 | 18.25 |
| mav_unheard/gender | 18.75 | 18.60 | 18.90 | 19.55 | 19.80 | 19.05 | 18.70 | 18.85 |
| mav_heard/gender | 16.30 | 16.10 | 15.55 | 16.35 | 19.55 | 16.15 | 16.10 | 16.75 |
| vox_unheard/gender | 11.80 | 11.50 | 12.40 | 12.75 | 11.75 | 12.75 | 11.75 | 11.20 |
| flag_heard/no_gender | 11.37 | 10.66 | 11.26 | 12.20 | 11.61 | 11.26 | 11.37 | 11.49 |
| mav_unheard/no_gender | 13.00 | 13.25 | 13.35 | 13.65 | 14.35 | 13.55 | 13.05 | 13.30 |
Error rate at the EER threshold on the gender cells (FA = negatives above it, FR = positives below it):
- Age dominates. FA by face-voice age gap (calibrated, years) <3 / 3-6 / 6-10 / 10-15 / >15: flag 48 / 40 / 28 / 24 / 4%,
  MAV-unheard 36 / 36 / 28 / 16 / 3%. FR rises with the gap of the POSITIVE pair: MAV-unheard 7 / 12 / 20 / 27 / 62%,
  flag 16 / 17 / 19 / 16 / 21%. When the voice-age estimate misses by > 15 years a true pair is mostly rejected.
- Gender confidence does not matter (FA 11-25% across bins, no trend).
- Short voices fail more: FR flag 26% (<= 2 s), 23% (2-3 s), 20% (3-5 s), 15% (5-8 s), 7% (> 8 s).
- Errors concentrate on identities: the worst 20% of voice identities carry 40% (flag, 14 ids) to 72-79% (MAV, Vox)
  of the errors.
- Member kinds are near copies (score correlation 0.93-0.99); on 9-13% of trials all four kinds are wrong, the
  family is wrong on 16-19%. The fn_r100_clip kind alone ties the family on the gender cells; farl_cliph is the
  weakest there on CV (but it helps g_bn on the dev estimator, `ground_v0/LOOKBACK.md` section 4).
Reading: within a gender, p027 ranks mostly by age agreement; the rest of the identity signal is weak and shared by
all members. Two cheap levers follow (CPU, no training), then one GPU lever.

## Step 2. Track and age-cue options on CV (`track.py`, `runs/track.out`), fixed before any result
All from p027's member scores (cue-free similarity = family - cues, as tailor_v9 step 5), holdout + full:
- A. Age-cue SHAPE, same on both tracks: cue = -f(gap) / 10 with f = min(gap, cap), cap in {8, 10, 12, 15, 20, inf}
  (inf = p027), or max(gap - d, 0), d in {1, 2, 3}; weights a_ng, a_g in {0.045, 0.06, 0.075, 0.09}.
  Motivation: the FR curve above (positives with large voice-age misses are rejected).
- B. Gender-track member mix (a track switch, allowed): kind weights in {0, 0.5, 1, 1.5} for the gender track only,
  no_gender track unchanged; selection on the mean of the CV gender cells (flag_heard/gender, mav_unheard/gender).
- A+B: B on top of the CV-best A.
Selection on CV only (cv_overall for A, the CV gender-cell mean for B); then the new estimator (full) for the
selected setting, against the bar above.

### Step 2 results (2026-10-31; NEW = new dev estimator, not CodaBench): NO WINNER
| setting (selected on CV) | CV | CV gender cells | NEW holdout | NEW full | g_en | g_bn | ng_en | ng_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p027 (reconstructed exactly, CV 15.224) | 15.22 | 18.26 | 16.96 | 16.95 | 18.65 | 21.92 | 13.45 | 13.79 |
| A: dead zone 2 y, a_ng 0.045, a_g 0.075 | 15.11 | 18.12 | 16.73 | 16.89 | 18.65 | 22.06 | 13.33 | 13.51 |
| B: gender-track kinds (1.5, 1.5, 1, 0) | 15.03 | 17.87 | 16.88 | 17.01 | 18.44 | 22.36 | 13.45 | 13.79 |
| A+B: (1, 0.5, 0.5, 0) | 14.91 | 17.72 | 16.60 | 16.97 | 18.44 | 22.60 | 13.33 | 13.51 |
Kind order: fn_r100_clip, fn_r100_fc7_clip, mlp, farl_cliph. Tables `runs/track_{A,B,AB,top}.csv`.
- A: capping the gap hurts at every cap (CV 15.44-15.64 at caps 8-15): large gaps carry the cleanest negatives
  (FA 3% above 15 years). A small dead zone is a tie (NEW full -0.07).
- B: CV picks a gender track without the farl_cliph kind (CV gender cells -0.39); on the dev estimator g_en improves
  (-0.21) and g_bn gets worse (+0.44): again MAV-unheard is not a proxy for Bangla when members trade languages.
- A+B is the largest CV gain of the phase (-0.32) with a NEW full tie (+0.02); holdout NEW -0.37 but full is the bar.

## Step 3. Face flip averaging at scoring time (`flip_extract.py`, `flip_score.py`), fixed before any result
Every face encoder block of every p027 member: L2(L2(e(x)) + L2(e(flip x))), arcface_r100 unchanged (its cache is
flip-averaged already). Flipped embeddings with the cache recipes (parity on unflipped inputs >= 0.999 cosine) for
the 4,444 dev faces and the 9,757 CV faces of the flag/MAV cells (all cv_overall cells). Same trained models, same
Scorer; nothing is fitted. Families fam24_flip (holdout) / fam24_flip_full vs p027 with the bar above.

### Step 3 results (2026-10-31; NEW = new dev estimator, not CodaBench): borderline, at the upload-candidate edge
Parity of the flip pipeline on unflipped inputs: cosine 1.0000 for all 8 encoders. Member CV change (holdout, 24
members): mean -0.06 (fn_r100_clip kind -0.07 to -0.21; mlp and farl_cliph about 0).
| family | CV | NEW holdout | NEW full | ng_en | ng_bn | g_en | g_bn | old est full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p027 fam12_g09_s6 | 15.22 | 16.96 | 16.95 | 13.45 | 13.79 | 18.65 | 21.92 | 20.66 |
| fam24_flip (same models, flip-averaged faces) | 15.19 | 17.02 | 16.85 | 13.33 | 13.38 | 19.06 | 21.64 | 20.48 |
- Full NEW -0.10 with CV -0.03: exactly on the 0.1 upload-candidate line; the holdout NEW goes the other way (+0.06).
  Same models and a fixed transform, so this is not seed noise, but 0.1 is about one sd of the estimator's error on
  differences (0.11). Reading: flip averaging is a small, probably real, smoothing (no_gender Bangla -0.41), not a lever.
- Not frozen: tv2.system has no flip path yet (eval faces would need the flipped embeddings too). Zip for a dev
  upload if wanted: the run dir of fam24_flip_full (tailor_v7/x8/runs/*_fam24_flip_full/fam24_flip_full.zip); it must be
  frozen first (rule: every CodaBench system is frozen and verified).

## Step 4. Screen new face encoders for voice information beyond gender and age (USER 2026-10-31: "What next. Do it")
Why: across tailor_v5-v7 the error on attribute-matched negatives moved only with new FEATURES (PE-Core, B6), never
with losses or scoring, and step 1 shows the gender lists are limited by exactly that. Full extraction of a large face
encoder takes ~11 h (748k faces at 18/s), so candidates are screened first on a subset. Fixed before any result:
- Candidates (timm, HF, pinned revisions; face encoders are unrestricted by the rules; licences from the model cards):
  metaclip2_g14 = vit_gigantic_patch14_clip_224.metaclip2_worldwide @ e85b88e (cc-by-nc-4.0),
  clip_bigg14 = vit_gigantic_patch14_clip_224.laion2b @ 074c3d7 (apache-2.0),
  pe_lang_g14 = vit_pe_lang_gigantic_patch14_448.fb @ e08e9f2 run at 336 like PE-Core G (apache-2.0),
  aimv2_1b = aimv2_1b_patch14_224.apple_pt @ a87c971 (apple-ascl),
  eva02_e14 = eva02_enormous_patch14_clip_224.laion2b_plus @ 201ef5a (mit; skipped if it does not fit in 12 GB).
  All on the loose 224 image (r224), timm pretrained_cfg mean/std, fp16, timm head output, L2.
- Faces (`screen_extract.py`): training identities only (CV held-out ids excluded), seed 0: FLAG <= 8 per id, MAV v1
  <= 4, 1,500 random VoxCeleb2-dev ids + the 454 South Asian ones x 3, 1,500 South Asian VoxBlink2 (savb) + 500 other
  VoxBlink2 ids x 4; plus the CV faces of the flag/MAV cells. No dev or eval face is read in step 4.
- Probe (`screen.py`): kernel ridge from a face feature set (L2 blocks / sqrt(k), centred) to the identity-mean voice
  (WeSpeaker r293 + VoxBlink2 SimAM-R100 blocks), fitted on training-identity means; lambda from {0.01, 0.1, 1, 10}
  x mean kernel diagonal, chosen on an 80/20 split of the training identities. Score = cosine(predicted voice,
  centred voice) on the CV trials of the flag/MAV cells. Metrics: gender-cell mean EER, and the MATCHED EER (all
  positives vs negatives with |calibrated age gap| <= 5 y, pooled over the three flag/MAV gender cells).
- Trust check: with base = the p024 face set (6 encoders), adding pe_core_g14 must lower the matched EER (PE-Core G
  gave a real CodaBench gain, p026). If not, the screen is not trusted and nothing is extracted on its word.
- Rule: base = the 9 p027 face encoders; a candidate goes to full extraction if base + candidate lowers the matched
  EER by >= 0.5 and the gender-cell mean by >= 0.3. At most the best two, in order of matched gain.

### Step 4 screen result (2026-10-31, `screen.py`, `runs/screen_known.out`): TRUST CHECK FAILED, screen not used
Subset: 21,846 faces (11,758 training faces of 4,033 training identities + 9,757 CV faces); 19,376 flag/MAV CV
trials, matched set 5,850 trials (1,006 matched negatives).
| feature set | matched EER | gender-cell mean |
|---|---:|---:|
| p024 set | 30.02 | 26.06 |
| p024 + pe_core_g14 | 30.02 | 25.82 |
| p027 set (9) | 29.72 | 25.98 |
| clip_vitl14 / clip_vith14 / farl_b16 alone | 30.72 / 32.41 / 33.50 | 26.84 / 28.60 / 28.11 |
| pe_core_l14 / pe_core_g14 / metaclip2_vith14 alone | 32.97 / 33.00 / 32.80 | 29.34 / 28.30 / 30.19 |
The ridge probe (4k identity means) is far weaker than a trained head (gender cells 26 vs 18) and does not see
PE-Core G's real gain (matched 30.02 = 30.02) or the trained-head ranking (CLIP-L best alone here, PE-Core G best
in tailor_v8). Per the rule nothing is chosen on its word; the candidate extractions were stopped before they ran.

## Step 4b. MetaCLIP 2 ViT-bigG/14 (pass fgen5), the decisive test (`sweeps/v10_mc2g.sh`, `runs/v10_mc2g.out`)
Choice by prior, not by the screen: its ViT-H sibling (g_pemc) is what p027 added (look-back: holdout -0.69 on the new
estimator vs g_pe), and its training data are worldwide (300+ languages). 53 faces/s on dummy input (4.1 GB VRAM);
real extraction ~46/s, ~4.5 h for 748k faces. Plan and rule are in the script header: members g_pemg (g_pemc
configs with metaclip2_vith14 -> metaclip2_g14), family fam12_pemg vs its 3-seed twin fam12_peg_pemc_g09 (15.21 /
NEW full 16.86); gain >= 0.1 with CV not worse by > 0.1 -> seeds 3-5 and fam12_pemg_s6 vs p027.

## Step 5. Confidence-weighted age cue (`agecon.py`, `runs/agecon.out`; CPU, no training), fixed before any result
USER 2026-11-01 00:00: "No need to freeze it or not upload. need more better result." (fam24_flip is dropped.)
Data expansion checked and dropped: South Asian VoxBlink2 is exhausted (6,190 of 7,276 metadata speakers fetched, the
rest unavailable; Bengali excluded); accent-screening the 50,875 English VoxBlink2 speakers needs ~110 h of downloads
at the old ~450 clips/h, and random extra speakers were a tie (tailor_v6 E3).
Motivation: step 1, positives with a large voice-age miss are rejected (62% FR at > 15 y). Ages from frozen models on
the MiVOLO scale (tailor_v9/ages.py: linear maps fitted on TRAINING identities). Disagreement per pair:
sv = std(voice age: audeering 6-layer, 24-layer, ridge), sf = |MiVOLO - InsightFace face age|.
Cue = -|MiVOLO face age - audeering voice age| / 10 x c, with c = 1 / (1 + (u / s0)^2):
u = sv (V) or sqrt(sv^2 + sf^2) (VF); s0 in {2, 3, 4, 6, 8}; weights a_ng, a_g in {0.06, 0.075, 0.09, 0.12}; p027's
gender cue unchanged. Same on both tracks and languages. Selection on holdout CV; NEW full vs p027 with the usual bar.

### Step 5 results (2026-11-01; NEW = new dev estimator, not CodaBench): REPLACEMENT CANDIDATE
Voice-age spread sv: CV median 2.2 y (p90 4.1), dev median 2.2 (p90 4.3); with the face-age spread (VF) much larger
(dev p90 19.8) and worse at every s0 (best CV 15.29, NEW full 17.47): the face-age disagreement is noise for this.
| setting | CV | NEW holdout | NEW full | g_bn | g_en | ng_bn | ng_en |
|---|---:|---:|---:|---:|---:|---:|---:|
| p027 | 15.22 | 16.96 | 16.95 | 21.92 | 18.65 | 13.79 | 13.45 |
| **SELECTED (CV): V, s0 8, a_ng 0.06, a_g 0.075** | **15.12** | **16.62** | **16.70** | 21.78 | 18.44 | 13.65 | 12.94 |
| diagnostic: no confidence, a_g 0.075 | 15.19 | 16.98 | 17.05 | 22.09 | 18.85 | 13.79 | 13.45 |
| diagnostic: V, s0 8, p027 weights (0.06 / 0.06) | 15.17 | 16.73 | 16.62 | 21.64 | 18.24 | 13.65 | 12.94 |
| diagnostic: V s0 6 / 12 / 16 (a_g 0.075) | 15.15 / 15.15 / 15.12 | 16.78 / 16.81 / 16.87 | 16.85 / 16.83 / 16.95 | | | | |
- Passes the replacement bar (NEW full -0.25, CV -0.11); holdout NEW agrees (-0.35); all four cells better.
- The gain is the confidence weight itself (the weight change alone is +0.09 worse). Over s0 the NEW full curve is
  bumpy (6: 16.85, 8: 16.70, 12: 16.83): the pick sits on a peak, so the expected real gain is ~0.15-0.25.
- Scorer option `score.age_agree.conf: {s0}` (tv1.score / tv1.attrs.age_confidence) + per-track `age_agree.w`;
  frozen stats calib24 + conf_age_{w,mu,b} (tv2.system); tests in tests/test_heads.py (259 pass). Eval path: the
  inputs come from passes vattr / vgen / voice (aud6, aud24 age; ridge voice encoders), already in tv2.evallists.

## Step 4b result (2026-11-03 00:19, `sweeps/v10_mc2g.sh`, log `runs/v10_mc2g.out`): MetaCLIP2-G PASSES its rule
- Members g_pemg (holdout CV / old estimator full), vs g_pemc twins (gender w 0.03, so only roughly comparable):
  A 15.35 / 20.95 (15.28 / 21.34), B 15.72 / 21.94 (15.67 / 21.59), C mlp 16.04 / 21.98 (17.00 / 22.86),
  D 16.36 / 21.65 (16.45 / 21.67). The MLP member gains most.
- fam12_pemg: holdout CV 15.10, NEW dev estimator full 16.59 (holdout-run zip 16.91), old estimator full 20.23;
  vs fam12_peg_pemc_g09 15.21 / 16.86: gain 0.27, CV better by 0.11 -> step 4 runs (`sweeps/v10_pemg_s345.sh`).
- Kind B (widest face input, ~8.2k dims) overflows the 12 GB GPU (WSL spills to system RAM): 19 min holdout vs ~3.

## Step 4c-d result (2026-11-03, `sweeps/v10_pemg_s345.sh`, `v10_pemg_freeze.sh`): REPLACEMENT for p027
- fam12_pemg_s345 (seeds 3-5 alone): CV 15.17 / new full 16.72. fam12_pemg_s6: CV 15.09 / new full 16.60
  (12.94 / 13.51 / 18.42 / 21.54) / holdout-run 17.03 / old full 20.21, vs p027 15.22 / 16.95: gain 0.35, CV -0.13.
- Agecon (p027-selected setting, unchanged) on top: CV 14.98, new full 16.61, holdout-run 16.82 -> tie on the
  decisive number, not stacked (`agecon.py pemg`, `runs/agecon_pemg.csv`).
- Frozen `cand_fam12_pemg_s6`, verified; zip `subs/tailor_v10_fam12_pemg_s6_full.zip` = recommended upload.

## Steps 6-7 (2026-11-03, USER "Go" on the plan: 1 combined giants, 2 SigLIP2-G), rules fixed in the sweep headers
- Trainer fix first (`tv1.train.HOST_BANK_BYTES` = 6 GiB): a wider face bank stays in host RAM, only the 512 drawn
  rows go to the GPU per step. Checked: draws bit-identical to the GPU bank; GPU memory 14.4 -> 3.1 GB on the kind-B
  pemg bank (11.3 GB); ~45 s copy overhead per head. 23 head tests pass. Old runs are unaffected (same numbers).
- Step 6 `sweeps/v10_gg.sh`: g_gg = g_pemg with PE-Core L -> PE-Core G; fam12_gg / fam16_gg vs fam12_pemg.
- Step 7 `sweeps/v10_s2g.sh`: pass fgen6 SigLIP 2 giant-opt/16 256 (`siglip2_g16`, 1536-d, apache-2.0, declared);
  g_pes2 = g_pemg with MetaCLIP2-G -> SigLIP2-G; fam12_s2 / fam16_s2 vs fam12_pemg. Starts after step 6.
- tv2.evallists now runs fgen5 too (cand_fam12_pemg_s6 needs metaclip2_g14 on new lists).
- Power cut: `setsid nohup bash tailor_v10/sweeps/v10_resume2.sh > /dev/null 2>&1 < /dev/null &`

## CodaBench p028 and p029 (relayed by the user 2026-11-03)
| | ng_en | ng_bn | g_en | g_bn | overall | new estimator |
|---|---:|---:|---:|---:|---:|---:|
| p029 fam12_pemg_s6 (MetaCLIP2-G) | 12.70 | 13.23 | 18.53 | 20.98 | **16.36** | 16.60 |
| p028 fam12_g09_s6_agecon | 12.70 | 13.37 | 18.53 | 21.53 | 16.53 | 16.70 |
| p027 fam12_g09_s6 | 12.70 | 13.66 | 18.94 | 21.53 | 16.71 | 16.95 |
- p029 = NEW BEST; real gain 0.35 = predicted 0.35. p028 real gain 0.18 (predicted 0.25). The new estimator ranked
  all three right; offsets -0.17 to -0.25.
- Both gain on ng_bn and g_en; only MetaCLIP2-G moves g_bn (-0.55). Agecon helps g_en exactly as much as MetaCLIP2-G
  (-0.41 each) and ng_bn by 0.29; on top of p029 it tied on the estimator (16.61), so it is not stacked.
- Systems renamed `p028_fam12_g09_s6_agecon`, `p029_fam12_pemg_s6` (system.json name updated, read-only).
- p029 is the reference for steps 6-7 (it is the same system as cand_fam12_pemg_s6 in the sweep headers).
- Archive on E: (USER REQUEST): staged `tailor_data/archive_stage/p029_fam12_pemg_s6/`, the user runs
  `bash tailor_data/archive_stage/archive_p029.sh`.

## Step 6 result (2026-11-03 03:17, `sweeps/v10_gg.sh`): PE-Core G + MetaCLIP2-G in one head FAILS its rule
| family (3 seeds) | holdout CV | new estimator full (not CodaBench) |
|---|---:|---:|
| fam12_pemg (reference) | 15.10 | 16.59 |
| fam12_gg (g_gg replaces g_pemg) | 15.21 | 16.78 |
| fam16_gg (g_gg added) | 15.12 | 16.56 |
- Neither reaches a gain of 0.1 -> stop, no seeds 3-5. Both giants in one face set do not beat the two in separate
  members. Step 7 (SigLIP2-G) started by itself.

## Seed study (2026-11-03, `seeds.py`, `runs/seeds.csv`; USER: "6 seeds for the same thing, how does it help?")
CPU only. p029's 12 configs, every subset of the 6 seeds (63), rescored exactly from the per-seed similarities (the
seeds 0-2 *_g09 runs kept only the mean; per seed = original seed + the gender-term shift, which is head-independent
to 1.2e-7). k = 6 reproduces p029 (CV 15.095 / new full 16.60). New = new dev estimator, not CodaBench.
| seeds per config | heads | subsets | CV mean (min-max) | new full mean (min-max) |
|---:|---:|---:|---|---|
| 1 | 12 | 6 | 15.17 (15.12-15.25) | 16.75 (16.62-16.90) |
| 2 | 24 | 15 | 15.14 (15.05-15.21) | 16.67 (16.54-16.85) |
| 3 | 36 | 20 | 15.13 (15.06-15.22) | 16.63 (16.47-16.77) |
| 4 | 48 | 15 | 15.12 (15.06-15.19) | 16.58 (16.53-16.68) |
| 5 | 60 | 6 | 15.11 (15.08-15.13) | 16.58 (16.53-16.64) |
| 6 | 72 | 1 | 15.10 | 16.60 |
- Seed averaging gains ~0.15 on the estimator from 1 to 4 seeds, then flat. Its main value is lower variance: a
  3-seed family can land anywhere in 16.47-16.77 depending on which seeds, which is the size of the gains we select on.
- Same 48 heads spent on fewer configs (8 configs x 6 seeds): drop e_s2 CV 15.17 / new 16.41; drop g_peg 15.33 / 16.61;
  drop g_pemg 15.24 / 16.98. Dropping the p024-set members (no giant face encoder) helps the estimator by 0.19 and
  costs 0.07 CV. Post-hoc (best of 3 drops), so a lead to test, not a result.
- Frozen `cand_fam8_pg_s6` (`sweeps/v10_drop_freeze.sh`): new full 16.41 (12.75 / 13.66 / 18.02 / 21.23), holdout-run
  zip 16.76 (p029 17.03), CV 15.17; verified (zip 1e-6). Upload candidate. First freeze attempt listed the
  `*_g_peg_g09` rescore copies (no checkpoints) and broke at verify; `tv2.system.freeze` now refuses such members.

## Pruning study (2026-11-03, `prune.py`, USER: "final system with minimum total heads without result loss")
Fixed before any result: pool 4 kinds x {e_s2, g_peg, g_pemg} x 6 seeds; J = (new estimator on the holdout-run zip +
holdout CV) / 2; backward elimination while J rises by <= 0.05; then the smallest seed count within 0.05 of 6 seeds;
stability = the same elimination on seeds 0-2 and on seeds 3-5. The full-run zip is reported only. Repeat on the final
pool once SigLIP2-G is decided.
### Pruning result (2026-11-03, `runs/prune.out`, `runs/prune.csv`; new estimator = not CodaBench)
| step | configs x seeds | heads | CV | new holdout-run (selection) | new full (check) |
|---|---|---:|---:|---:|---:|
| p029 | 12 x 6 | 72 | 15.10 | 17.03 | 16.60 |
| after 7 drops | 5 x 6 | 30 | 15.00 | 16.35 | 16.69 |
| + seeds cut | 5 x 4 | 20 | 15.02 | 16.43 | 16.60 |
| cand_fam8_pg_s6 (drop e_s2, post-hoc) | 8 x 6 | 48 | 15.17 | 16.76 | 16.41 |
- Kept: r100_clip/g_peg, r100_fc7_clip/e_s2, r100_fc7_clip/g_pemg, mlp/g_peg, mlp/g_pemg. Order of drops: FaRL e_s2,
  FaRL g_pemg, FaRL g_peg, mlp e_s2, r100_clip e_s2, r100_clip g_pemg, r100_fc7 g_peg.
- 20 heads (72 -> 20) = p029 on the full-run estimator (16.60) with CV 15.02: same result at under a third of the heads.
- The selection number improved by 0.68 but the check number did not move: past the first drops the elimination
  chases noise of the holdout-run heads. Subset gains under ~0.3 on one set of heads are not real.
- Stability: seeds 3-5 alone keep 6 configs (the 5 above + r100_clip/g_pemg), FaRL dropped first again; seeds 0-2
  alone stop after one drop (r100_fc7/g_pemg). Stable part: the FaRL kind adds least; e_s2 MLP and r100_clip go.

## Step 7 result (2026-11-03 07:02, `sweeps/v10_s2g.sh`): SigLIP2-G (`siglip2_g16`, pass fgen6) FAILS its rule
- Extraction: 37 transient read errors (`OSError: [Errno 12] Cannot allocate memory`, 34 vox2test + 3 mavv1) made the
  first member stop on missing rows; redone with `--retry-errors --workers 2` (`sweeps/v10_s2g_retry.sh`), row counts
  then equal metaclip2_g14 (36,233 / 49,720).
- Members (holdout run, new estimator = not CodaBench), g_pemg -> g_pes2: r100_clip CV 15.35 -> 15.65, est 17.39 ->
  17.98; r100_fc7 15.72 -> 15.80, 17.29 -> 18.38; mlp 16.04 -> 16.11, 19.09 -> 19.57; FaRL 16.36 -> 16.85, 17.55 -> 18.54.
  Worse on all 4 kinds, estimator by 0.5-1.1.

| family (3 seeds) | holdout CV | new holdout-run | new estimator full (not CodaBench) |
|---|---:|---:|---:|
| fam12_pemg (reference) | 15.10 | 17.03 | 16.59 |
| fam12_s2 (g_pes2 replaces g_pemg) | 15.21 | 17.23 | 17.01 |
| fam16_s2 (g_pes2 added) | 15.14 | 17.14 | 16.86 |
- Neither reaches a gain of 0.1 (both are worse) -> stop, no seeds 3-5. SigLIP2-G is not used; MetaCLIP2-G stays the
  second giant. The final group-level prune runs on the pool without it (4 kinds x {e_s2, g_peg, g_pemg}).

## Final group prune (2026-11-03, `prune2.py`), protocol fixed before running
Pool = p029 (4 kinds x {e_s2, g_peg, g_pemg} x 6 seeds = 72 heads). Reference R = the pool itself.
Groups = 4 head kinds + 3 face variants; a step drops one whole group (never single configs: the config-level prune
chased noise). A drop is allowed only if, versus R, ALL hold: new estimator holdout-run <= R + 0.05, new estimator full
<= R + 0.05 (two independently trained head sets must agree), holdout CV <= R + 0.10. Among allowed drops take the one
with the lowest mean of the two estimator readings; stop when none is allowed. Then seeds: the smallest k (seeds 0..k-1)
meeting the same three conditions. Output = the smallest system with no loss on either head set.
### Final group prune result (`runs/prune2.out`, `prune2.csv`, `prune2_check.csv`; new estimator = not CodaBench)
| system | heads | CV | new holdout-run | new full |
|---|---:|---:|---:|---:|
| p029 (4 kinds x 3 variants x 6 seeds) | 72 | 15.10 | 17.03 | 16.60 |
| step 1: drop e_s2 (= cand_fam8_pg_s6) | 48 | 15.17 | 16.76 | 16.41 |
| step 2: drop FaRL kind -> fam6_pg (r100_clip, r100_fc7_clip, mlp x g_peg, g_pemg), 6 seeds | 36 | 14.87 | 16.54 | 16.56 |
| fam6_pg, 4 seeds | 24 | 14.86 | 16.53 | 16.49 |
| fam6_pg, 3 seeds (0-2 / 3-5) | 18 | 14.97 / 14.88 | 16.56 / 16.53 | 16.53 / 16.67 |
| fam6_pg, 1 seed (range over seeds 0..5) | 6 | 14.90-15.05 | 16.39-16.89 | 16.54-16.74 |
- Step 3 (any further group drop) breaks the rule (full +0.14 to +0.45). The rule's minimum is 1 seed = 6 heads; it holds
  for EVERY single seed (check, report only): CV better than p029 by 0.05-0.20, holdout-run better by 0.14-0.64, full
  within -0.06/+0.14 of p029. So 6 heads = p029 within noise; 18-24 heads are slightly steadier.
- Reading: FaRL and the p024 face set (e_s2) add nothing once both giants are in; the 72-head p029 is mostly redundancy.
  Versus cand_fam8_pg_s6 (48 heads): better CV and holdout-run, slightly worse full (16.49-16.56 vs 16.41) = a tie.
- Not an upload candidate on gain (full reading is a tie with p029); it is the "minimum heads, no loss" system.

## Step 8. Face flip averaging on the current systems (USER 2026-11-03 "Do 1"), fixed before any result
Step 3's flip TTA (L2(L2(e(x)) + L2(e(flip x))) per face encoder block, no retraining, nothing fitted) on the p029 pool.
New: flipped metaclip2_g14 embeddings (pass fgen5) for the same targets (members share p027's rows_snapshot
voxblink2 face 32569 / voice 32326, so the target faces are identical). All 48 member runs (4 kinds x {e_s2, g_peg,
g_pemg} x {seeds 0-2, 3-5}, holdout + full) rescored as `<member>_flipb` with per-seed sims.
Systems, each compared with ITSELF unflipped (same models): p029 (72 heads), cand_fam8_pg_s6 (48), fam6_pg 6 seeds
(36), fam6_pg seeds 0-3 (24). Pass = new estimator full-run gain >= 0.1 with CV not worse by > 0.1 (holdout-run
reading reported). Then the best flipped system is compared with p029 unflipped on the usual bar (>= 0.2 replacement,
0.1-0.2 candidate). A system needs a flip path in tv2.system before it can be frozen; that is built only if one passes.
### Step 8 result (2026-11-03 07:45, `runs/v10_flipb.out`, `flip_eval.py`, `runs/flip_eval.csv`): NOT A LEVER
Flipped metaclip2_g14 parity 1.0000. New estimator, not CodaBench; cells ng_en / ng_bn / g_en / g_bn.
| system | heads | CV orig -> flip | holdout-run orig -> flip | full orig -> flip | full cells flip |
|---|---:|---|---|---|---|
| p029 | 72 | 15.10 -> 15.14 | 17.03 -> 17.03 | 16.60 -> 16.66 | 13.33 / 13.22 / 18.83 / 21.27 |
| cand_fam8_pg_s6 | 48 | 15.17 -> 15.16 | 16.76 -> 16.73 | 16.41 -> **16.18** | 12.55 / 13.22 / 17.83 / 21.14 |
| fam6_pg_s6 | 36 | 14.87 -> 14.90 | 16.54 -> 16.48 | 16.56 -> 16.68 | 13.05 / 13.65 / 18.62 / 21.41 |
| fam6_pg_s4 | 24 | 14.86 -> 14.83 | 16.53 -> 16.58 | 16.49 -> 16.61 | |
- By the letter of the rule only cand_fam8_pg_s6 passes (full -0.23, CV -0.01). Not adopted: the mean full change over
  the 4 systems is +0.02, p029 (a superset of cand_fam8) gets worse, the second head set (holdout run) does not move
  (-0.03), and cell changes go both ways by 0.2-0.6 from system to system. The best of 4 noisy differences (sd ~0.11)
  is expected near -0.2 by chance alone. Same reading as step 3 (-0.10 full, +0.06 holdout-run): flip averaging is
  noise at this level. No tv2.system flip path is built. cand_fam8 + flip (16.18) would be two stacked post-hoc picks.
- Follow-up (USER asked why 16.18): on cand_fam8 the flip change per 3-seed half is full -0.07 / -0.06, holdout-run
  -0.12 / -0.10 (all four negative), but all 6 seeds give full -0.23 / holdout-run -0.03: the 6-seed numbers are not
  the average of the halves, i.e. threshold steps (one pair moves an EER cell by ~0.1-0.2). Flipping one group only:
  full -0.03 to -0.24 (fc7 kind -0.24), holdout-run +0.01 to +0.06; the parts do not add up. Best reading: a small real
  flip effect on this system (~-0.05 to -0.1) plus luck at the threshold; 16.18 overstates it. Why cand_fam8 itself
  is good (16.41): no e_s2 (the weaker p024 face set dilutes the giants) while keeping FaRL (g_bn 21.23 vs fam6 21.51).

## CodaBench p030 (relayed by the user 2026-11-03): cand_fam8_pg_s6 = 16.22, NEW BEST
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| p030 CodaBench | 12.70 | 13.23 | 18.13 | 20.84 | 16.22 |
| p029 CodaBench | 12.70 | 13.23 | 18.53 | 20.98 | 16.36 |
| p030 new estimator (not CodaBench) | 12.75 | 13.66 | 18.02 | 21.23 | 16.41 |
- Real gain 0.14 (predicted 0.19), all of it on the gender lists; the no_gender cells are identical. System renamed
  p030_fam8_pg_s6. Dropping the p024 face set (e_s2) is confirmed on CodaBench.
- USER 2026-11-03: keep p030 + flip averaging (new estimator 16.18) for a test in the final phase ("16.18 is still
  promising"). Dev zip written: `subs/tailor_v10_fam8_pg_s6_flip_full.zip` (sha1 d66d97e4386361d3394058866f147ee577c99e40;
  writer checked: the same code reproduces the p030 zip to 1e-6; same pair ids and order). NOT FROZEN: tv2.system has
  no flip path yet, so it may not go to CodaBench until the flip path is built, frozen and verified (eval faces need
  flipped embeddings for every face encoder of the 16 members).

## CodaBench p031 (relayed by the user 2026-11-03): p030 + flip = 15.97, NEW BEST
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| p031 CodaBench | 12.30 | 12.94 | 17.92 | 20.71 | 15.97 |
| p030 CodaBench | 12.70 | 13.23 | 18.13 | 20.84 | 16.22 |
| p031 new estimator (not CodaBench) | 12.55 | 13.22 | 17.83 | 21.14 | 16.18 |
- Real gain 0.25, all four cells better; the estimator's -0.23 was right and the step 8 "threshold noise" reading was
  too pessimistic. LESSON: when the estimator and CV both point the same way on the full run, a 0.2 estimator gain on a
  fixed transform (same models) can be taken at face value; the per-half split under-reads it.
- Zip by `flip_zip.py` (sha1 d66d97e4...). NOT FROZEN: tailor_v11 step 0 builds the tv2.system flip path.

## Housekeeping 2026-11-03 (USER: "Go")
C: had 6.1 GB free (WSL vhdx 581 GB). Deleted 1,966 `*.pt` checkpoints (40.2 GB) from 602 superseded run dirs in
tailor_v2-v9/runs; configs, CV tables and dev/CV sims kept. Kept: every run that a symlink in `*/x8/runs` or a
`rescored_from`/path reference points to, and all e_s2/g_pe*/g_pemc/g_pemg member runs (16.7 GB). Frozen systems in
`tailor_data/systems/` hold their own checkpoints and were not touched. File list: `tailor_v10/runs/deleted_pt_2026-11-03.txt`.
C: gains the space only after `sudo fstrim -av` + diskpart `compact vdisk`.
