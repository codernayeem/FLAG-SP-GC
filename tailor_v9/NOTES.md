# tailor_v9: training-data selection (2026-10-30, USER: "something we can do about the selection of data that goes
in training ... filter out noises ... on one or two model only"; "GO (pc is for us for 2 day)")

Reference for the phase: p026 (holdout CV 15.30 / full estimator 20.61 / CodaBench 16.82). Whole-source and
source-share tests were done before (tailor_v5 A, tailor_v7 E9/E10); v9 filters single ROWS and IDENTITIES by quality.
Filters use training rows only (dev/eval never read) and touch only training masks: tv2.train excludes the held-out
identities first, so CV trials are identical to the reference. FLAG's 70 identities are never filtered.

## Step 0. Noise audit (`audit.py`, `runs/audit.out`, CPU)
cos_loo = cosine of a row to the mean of the other rows of its identity (faces ArcFace r100, voices WeSpeaker r293).
| group | face cos_loo < 0.3 | voice cos_loo < 0.3 | voice speech < 1.5 s | face/voice gender conflict (ids) |
|---|---:|---:|---:|---:|
| flag | 1.2% | 2.1% | 1.7% | n/a |
| mavv1 | 0.4% | 2.2% | 0.3% | 0% |
| vox2dev | 1.5% | 0.3% | 0.1% | 0.6% |
| vox2test | 0.7% | 0.6% | 0% | 0.8% |
| voxblink2 | 1.2% | 8.5% | 21.2% | 6.8% (3.1% both confident) |
Median voice cohesion: VoxBlink2 0.65 vs VoxCeleb2 dev 0.86. VoxBlink2 short clips are much worse: median voice
cos_loo 0.42 (speech <= 1 s), 0.50 (1-1.5 s), 0.64 (2-3 s), 0.79 (> 5 s). Faces are clean everywhere.

## Step 1. Filter probes (`filters.py`, `sweeps/v9_probes.sh`, `runs/v9_probes.out`), fixed before any run
Head = ref + PE-Core L (E6 e6_fadd_pe_core_l14), p024 member recipe, snapshot s2, holdout, seeds 0-2.
v9_ref reproduces it exactly: CV 15.62 / estimator 21.18. Entries over all external rows (training snapshot uses fewer):
| filter | what is dropped | entries (VoxBlink2) |
|---|---|---:|
| F1 | face rows cos_loo < 0.3 | 9,577 (620) |
| F2 | face rows in the bottom 10% of their identity (>= 5 rows) | 70,537 (2,355) |
| V1 | voice rows cos_loo < 0.3 | 6,850 (4,523) |
| V2 | voice rows in the bottom 10% of their identity | 61,737 (2,346) |
| S1 / S2 | voice rows with < 1.5 s / < 2.0 s VAD speech | 11,624 / 16,503 (11,247 / 15,959) |
| G | identities with face vs voice gender on opposite sides of 0.5 | 1,388 ids (1,353) |
| CV / CF | bottom 10% identities by voice / face cohesion | 2,457 / 2,469 ids |
| FVS / ALL | F1 + V1 + S1 / + G | |
| RV / RF / RID | random controls: as many voice rows as S1, face rows as F1, identities as G, per source | |
Rule: vs v9_ref CV >= 0.2 better and estimator not worse by > 0.35, AND better than its random control.

### Step 1 results (2026-10-30, one head, holdout, seeds 0-2; EST = estimator, not CodaBench): NEGATIVE
Training rows removed per run in brackets (face / voice, of 655,081 / 575,281).
| run | CV | dCV | EST | dEST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v9_ref | 15.62 | | 21.18 | | 19.25 | 19.49 | 22.00 | 23.98 |
| G (4,733 / 4,689) | 15.64 | +0.02 | 21.39 | +0.21 | 19.05 | 19.91 | 22.61 | 23.98 |
| S1 (0 / 7,452) | 15.43 | -0.19 | 21.13 | -0.05 | 18.65 | 19.77 | 22.40 | 23.71 |
| S2 (0 / 10,442) | 15.42 | -0.20 | 21.30 | +0.12 | 19.05 | 19.35 | 22.81 | 23.98 |
| V1 (0 / 4,258) | 15.57 | -0.05 | 21.27 | +0.09 | 19.05 | 19.63 | 22.40 | 23.98 |
| V2 (0 / 58,267) | 15.61 | -0.01 | 21.01 | -0.17 | 18.85 | 19.35 | 22.00 | 23.84 |
| F1 (8,628 / 0) | 15.83 | +0.21 | 21.55 | +0.37 | 19.25 | 19.49 | 23.22 | 24.25 |
| F2 (66,062 / 0) | 15.81 | +0.19 | 21.16 | -0.02 | 19.25 | 19.35 | 22.20 | 23.84 |
| CV (2,110 / 2,080) | 15.56 | -0.06 | 21.05 | -0.13 | 19.25 | 19.63 | 22.00 | 23.30 |
| CF (2,966 / 2,935) | 15.58 | -0.04 | 21.49 | +0.31 | 19.64 | 19.20 | 23.01 | 24.11 |
| FVS (8,628 / 10,261) | 15.59 | -0.03 | 21.18 | 0.00 | 19.05 | 19.63 | 22.20 | 23.84 |
| ALL (13,275 / 13,817) | 15.56 | -0.06 | 21.18 | 0.00 | 19.05 | 19.91 | 22.20 | 23.57 |
| T teacher (49,929 / 49,991) | 15.34 | -0.28 | 21.75 | +0.57 | 19.84 | 19.35 | 23.42 | 24.39 |
| control RV (0 / 7,024) | 15.70 | +0.08 | 21.25 | +0.07 | 19.05 | 19.63 | 22.20 | 24.11 |
| control RF (8,759 / 0) | 15.42 | -0.20 | 21.30 | +0.12 | 19.25 | 19.77 | 22.20 | 23.98 |
| control RID (5,297 / 5,281) | 15.44 | -0.18 | 21.58 | +0.40 | 19.64 | 19.63 | 23.22 | 23.84 |
- No filter passes (CV >= 0.2 better, estimator not worse by > 0.35, better than its random control). Removing RANDOM
  rows moves one head by up to 0.20 CV and 0.40 estimator: that is the noise floor of a one-head probe whenever the
  training rows change (other batches), and every filter is inside it. T is the only CV gain beyond it (-0.28) and costs
  +0.57 on the estimator: dropping the identities the model fits worst helps the held-out FLAG/MAV/Vox trials but not
  the dev lists.
- Reading: the head is robust to the noise we can measure (VoxBlink2 voice outliers, short clips, gender conflicts);
  the sampler draws VoxBlink2 for only ~5% of a batch outside the savb group, and SigLIP tolerates the few bad positives.
  Step 2 (family with the winners) is not run: there are no winners.

## Step 2. FLAG-like identities as a sampling group (`flaglike.py`, `sweeps/v9_fl.sh`, `runs/v9_fl.out`; USER: "Try it")
Logistic regression (C 0.1, balanced) on training rows: FLAG train (56 identities; the 14 CV held-out FLAG ids left out,
also for full systems) vs 60k external rows; faces PE-Core L, voices WeSpeaker r293. Leave-identity-out AUC: face 0.994,
voice 0.909. Identity score = mean of the per-modality z of the mean decision value (corr face/voice 0.57).
Top 2,000 of 14,820 candidates: 1,936 VoxBlink2 (1,866 savb, 13 sa, 121 other), 46 mavv1, 18 vox2dev: the most
FLAG-like third of savb. Control v9_random2000: same source mix at random (1,356 savb).
Group `fl` listed last in id_groups (takes its ids out of savb). Variants fixed in advance (4 p024 member configs,
holdout; reference fam6_e_s2 = holdout CV 15.64 / estimator 21.43, full 21.00):
A fl split out of savb (main savb .05 fl .05, late savb .125 fl .125); B fl on top (main vox2dev .3 fl .1, late sa .15
savb .15 fl .2); C late-heavy (main as A, late sa .1 savb .1 fl .3); R = B with the random group.
Results (holdout families of 4; EST = estimator, not CodaBench): NEGATIVE
| family | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| fam6_e_s2 (reference, p024 recipe) | 15.64 | 21.43 | 20.24 | 18.63 | 23.01 | 23.84 |
| fam4_flA (fl split out of savb) | 15.76 | 21.76 | 19.44 | 18.63 | 24.44 | 24.52 |
| fam4_flB (fl on top) | 15.72 | 21.79 | 19.44 | 18.63 | 24.44 | 24.66 |
| fam4_flC (fl late-heavy) | 16.04 | 21.95 | 19.44 | 19.20 | 24.24 | 24.93 |
| fam4_flR (B with random 2,000) | 16.05 | 21.66 | 19.84 | 18.07 | 24.64 | 24.11 |
- Every variant is worse on both CV and the estimator; the config diff vs the reference members is only the fl group.
- FLAG-like selection is no better than a random group of the same source mix (B vs R: CV -0.33, estimator +0.13).
  Even A, which keeps the savb + fl total share and only concentrates it on 1,866 of the 6,143 savb identities, loses:
  fewer distinct identities per share hurts more than domain similarity helps. The gender-list cells lose most (g_en +1.4).
- Together with step 1: data selection on top of the region groups is exhausted for this recipe; what helps is identity
  diversity (region groups, more identities), not cleaner or more target-like rows.

## Step 3. ECAPA2 voice encoder (2026-10-30, USER: "Try ECAPA2"; `sweeps/v9_ecapa2.sh`, `runs/v9_ecapa2.out`)
Jenthe/ECAPA2 @ 207cb6d (TorchScript, 192-d), trained on VoxCeleb2 dev only (paper sec. 5), cc-by-nc-4.0; declared.
New pass vgen6 (`tailor_v0/tailor/voice_ecapa2.py`). The model is slow here (~18 segments/s fp32, ~26-29 autocast fp16;
.half() fails in its scripted STFT; autocast vs fp32 cosine >= 0.99999 on FLAG voices), and every-window extraction
would be 2.34 M segments (22-36 h). So each clip uses at most 2 segments (whole < 3 s, first + last 3 s for 3-6 s, the
canonical windows at 1/4 and 3/4 above), ~14 clips/s, ~13 h for 656k clips; no windows stored (heads use clips only).
Voice-voice EER on 982 FLAG train clips (70 ids): ecapa2 3.47, wespeaker_r293 3.44, vb2_samr100ft 2.89, redimnet2_b6
2.21, ecapa_sb 4.52: not stronger than what we have (ReDimNet2, stronger, failed its probe in tailor_v7 E7).
Chain fixed in advance: probes (ECAPA2 alone, ref + ECAPA2, ECAPA2 replacing ecapa_sb; ref 15.94 / 21.50); members
v_ec (p024 + ecapa2) and v_ecg (p026's G members + ecapa2), holdout + full; families fam8_ec (= p026 with ECAPA2 in every
member) and fam16_ec (p026's 8 + the 8 new) vs p026 (15.30 / 20.61).
Results (2026-10-31; extraction 15:31-04:32, 0 errors beyond the files every voice pass fails on): TIE, p026 stays.
| probe (one head) | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| ref (E6) | 15.94 | 21.50 | | | | |
| ECAPA2 alone | 18.85 | 24.23 | 23.61 | 20.63 | 26.68 | 26.02 |
| ref + ECAPA2 | 15.97 | 21.21 | 18.85 | 19.63 | 22.81 | 23.57 |
| ECAPA2 replacing ecapa_sb | 16.05 | 21.22 | 19.25 | 19.20 | 23.01 | 23.43 |
| family | holdout CV | holdout EST | full EST | full ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p026 fam8_peg | 15.30 | 21.10 | 20.61 | 19.05 | 18.49 | 22.00 | 22.89 |
| fam8_ec (p026 + ECAPA2 in every member) | 15.16 | 20.52 | 20.69 | 19.25 | 18.21 | 22.40 | 22.89 |
| fam16_ec (p026's 8 + the 8 ECAPA2 members) | 15.19 | 20.81 | 20.64 | 19.05 | 18.35 | 22.40 | 22.75 |
- Probes fail (CV +0.03 / +0.11; estimator -0.29 is inside the one-head noise floor of step 1).
- Families: CV -0.14 / -0.11, full estimator +0.08 / +0.03 vs p026: no gain on the system that would be uploaded. The
  holdout family gains 0.58 on the estimator, the full family loses it again: the same holdout/full swing (~0.3-0.6) seen
  in tailor_v8 fam8_seg, so gaps of this size between families are noise. Not an upload candidate (full estimator worse).
- Voice side: ReDimNet v1, ReDimNet2 and ECAPA2 all tie or lose; stronger speaker encoders do not transfer to face-voice
  matching beyond the five we use. vgen6 stays extracted (not in tv2/evallists.py: no system uses it).

## Step 4: MetaCLIP2 (2026-10-31, USER: "go tailor_v9 & start working on MetaCLIP2"; `sweeps/v9_mc.sh`, table `mc_table.py`)
Lead from the look-back on the NEW dev estimator (`ground_v0/LOOKBACK.md`): g_pemc (+PE-Core L + MetaCLIP2) holdout
family 16.64 vs g_pe 17.33, full 16.94 vs 17.15. From now on the comparison uses the new estimator
(`ground_truth_v0/new/`, estimator, not CodaBench); the old one is still logged. Rule fixed before results, vs p026
(holdout CV 15.30 / full new estimator 17.06): CV better and new estimator better by > 0.3 = replacement; both better by
less = upload candidate.

Step 1, families of existing members (no training):
| family | holdout CV | new holdout | new full | old full |
|---|---:|---:|---:|---:|
| p026 fam8_peg (e_s2 + g_peg) | 15.30 | 17.22 | 17.06 | 20.61 |
| fam8_pemc_mix (e_s2 + g_pemc) | 15.51 | 17.00 | 16.98 | 20.75 |
| fam12_peg_pemc (e_s2 + g_peg + g_pemc) | 15.31 | 17.08 | 16.93 | 20.57 |
| fam8_peg_pemc (g_peg + g_pemc) | 15.37 | 16.94 | 16.96 | 20.92 |
- All ties: CV not better, new-estimator gain 0.08-0.13 (< 0.3). The g_pemc gain seen alone shrinks once mixed with
  p026's members.

Rule revised (USER 2026-10-31: "it should be like 0.1 ... I need as much as high score"). Measured resolution of the new
estimator on DIFFERENCES between systems (13 real CodaBench results, 78 pairs, `ground_truth_v0/new/backtest.csv`):
error sd 0.11, mean |error| 0.12, max 0.36; 2 of 31 close pairs in the wrong order (both real gaps <= 0.10). The 0.3 bar came
from the absolute error (MAE 0.29) and was too strict. New rule vs p026: new-estimator gain >= 0.2 with CV not worse by more
than 0.1 = replacement candidate; gain 0.1-0.2 with CV not worse by more than 0.1 = upload candidate (CodaBench decides).
Under it, step 1 gives one upload candidate: fam12_peg_pemc (16.93, gain 0.13, CV 15.31).

Step 2, new members g_pegmc (p024 recipe, face + pe_core_g14 + metaclip2_vith14), holdout and full, then families
(estimator, not CodaBench; old estimator in the table from `mc_table.py`):
| family | holdout CV | new holdout | new full | old full |
|---|---:|---:|---:|---:|
| p026 fam8_peg | 15.30 | 17.22 | 17.06 | 20.61 |
| fam8_pegmc (e_s2 + g_pegmc) | 15.51 | 17.00 | 16.98 | 20.75 |
| fam12_pegmc (e_s2 + g_peg + g_pegmc) | 15.40 | 17.14 | 17.06 | 20.79 |
| fam16_mc (e_s2 + g_peg + g_pemc + g_pegmc) | 15.46 | 16.82 | 17.11 | 20.88 |
- No replacement. MetaCLIP2 families gain on the holdout models (up to -0.40) but not on the full models (-0.08 to
  +0.05); the holdout-vs-full gap shows retraining noise of about 0.2-0.4 on top of the estimator's 0.11.
- Upload candidate (revised rule): fam12_peg_pemc only (full 16.93, gain 0.13 on full and 0.14 on holdout, CV 15.31):
  `tailor_v7/x8/runs/20261031T105144Z_fam12_peg_pemc_full/fam12_peg_pemc_full.zip`. Not frozen yet.
- fam8_pegmc and fam8_pemc_mix share CV 15.51 by coincidence (per-cell CVs differ).

## Step 5: score cue weights on p026 (2026-10-31, USER: "Start & go from step 2"; `cues.py`)
All cues are model-independent and added to every member, so p026's cue-free similarity = family - cues (checked against
one member rescored with both cues at 0: max error 5e-8). Grid fixed in advance: gender weight per track, age weight per
track (track switch allowed, no language switch), voice age audeering | ridge; selection on holdout CV.
- Current weights are the CV optimum for the age cue (a 0.06 on both tracks). Age cue off: CV 15.87, full 17.40-17.53
  (g_en 20.70 vs 18.85); a 0.09: ng_bn 15.09 vs 13.94 (the age cue hurts Bangla no_gender lists when stronger).
- Gender weight on no_gender lists 0.06-0.12: CV 15.19-15.23, new estimator full 16.92-16.97, holdout 17.13-17.19
  (p026 15.30 / 17.06 / 17.22). A small plateau; the gain is on ng_en (13.65 -> 13.25). On gender lists it does nothing.
- Ridge voice age: CV-best of the grid (14.87) but new estimator full 17.20-17.26 (worse; g_en 19.26, g_bn 22.06).

## Step 6: more age signals (`ages.py`), existing attribute caches only
Face age MiVOLO | InsightFace | mean; voice age audeering | aud24 | ridge | means; all mapped to the MiVOLO scale on
training identities. Same rule. Result (CV-best weights per source; estimator, not CodaBench):
| face | voice | CV | new hold | new full | ng_bn |
|---|---|---:|---:|---:|---:|
| mivolo | aud (p026 source) | 15.17 | 16.93 | 16.92 | 13.51 |
| mivolo | aud24 (CV-best overall) | 14.80 | 17.86 | 17.81 | 15.78 |
| mivolo | ridge | 14.85 | 17.59 | 17.42 | 14.22 |
| mivolo | aud+aud24+ridge | 14.99 | 17.39 | 17.16 | 14.51 |
| insight | any | 15.45-15.59 | 17.42-17.77 | 17.05-17.59 | |
- NEGATIVE: every voice-age model that helps CV hurts the dev Bangla lists (CV has no Bangla speech). InsightFace face
  age is worse than MiVOLO everywhere. The audeering 6-layer voice age stays.
- Only change kept: gender_agree.w 0.03 -> 0.09 (no_gender lists), built as a real system by rescoring the 16 members
  (`sweeps/v9_g09.sh` -> fam8_peg_g09).

Step 5 result, real systems (members rescored by `tv2.rescore`, then `tv2.family`; estimator, not CodaBench):
| family | holdout CV | new hold | new full | old full | full ng_en / ng_bn / g_en / g_bn |
|---|---:|---:|---:|---:|---|
| p026 fam8_peg | 15.30 | 17.22 | 17.06 | 20.61 | 13.65 / 13.94 / 18.85 / 21.78 |
| fam8_peg_g09 | 15.19 | 17.13 | 16.92 | 20.47 | 13.25 / 13.79 / 18.85 / 21.78 |
| fam12_peg_pemc_g09 (+ MetaCLIP2 members) | 15.21 | 16.91 | 16.86 | 20.64 | 13.25 / 13.79 / 18.44 / 21.95 |
- fam8_peg_g09 matches the analytic prediction exactly. fam12_peg_pemc_g09: gain 0.20 full / 0.31 holdout, CV -0.09 =
  replacement candidate under the revised rule (at its edge); fam8_peg_g09: gain 0.14 / 0.09, CV -0.11 = upload candidate.
- Frozen (CPU) as `tailor_data/systems/cand_fam12_peg_pemc_g09` and `cand_fam8_peg_g09`: original members +
  `score_override {gender_agree: {w: 0.09}}`, snapshot voxblink2 voice 32326 / face 32569. verify: zip within 1e-6
  (members differ by up to 0.06 on no_gender rows, the override itself). Zips `subs/tailor_v9_fam12_peg_pemc_g09_full.zip`,
  `subs/tailor_v9_fam8_peg_g09_full.zip`. Not on CodaBench yet.

## Step 7: 3 more seeds per member (`sweeps/v9_seeds.sh`, 50 min GPU)
Seeds 3-5 for all 12 configs of fam12_peg_pemc_g09 (holdout + full, gender_agree.w 0.09). Estimator, not CodaBench:
| family | CV | new hold | new full | full ng_en / ng_bn / g_en / g_bn |
|---|---:|---:|---:|---|
| p026 | 15.30 | 17.22 | 17.06 | 13.65 / 13.94 / 18.85 / 21.78 |
| fam12_peg_pemc_g09 (seeds 0-2) | 15.21 | 16.91 | 16.86 | 13.25 / 13.79 / 18.44 / 21.95 |
| fam12_s345 (seeds 3-5) | 15.32 | 16.92 | 17.00 | 13.33 / 13.79 / 18.83 / 22.05 |
| fam12_g09_s6 (seeds 0-5) | 15.22 | 16.96 | 16.95 | 13.45 / 13.79 / 18.65 / 21.92 |
| fam8_peg_g09 (seeds 0-2) | 15.19 | 17.13 | 16.92 | 13.25 / 13.79 / 18.85 / 21.78 |
| fam8_s345 (seeds 3-5) | 15.29 | 17.38 | 17.10 | 13.05 / 13.65 / 19.64 / 22.05 |
| fam8_g09_s6 (seeds 0-5) | 15.24 | 17.28 | 16.98 | 13.25 / 13.65 / 19.23 / 21.78 |
- Seed lottery measured: same configs, other seeds move CV by 0.10-0.11 and the new estimator (full) by 0.14-0.18,
  the same size as the gains we chase. Part of the 3-seed candidates' gain was lucky seeds.
- Rule: fam12_g09_s6 replaces its 3-seed twin (CV +0.01, full +0.09: not both worse by > 0.1). Honest gain vs p026:
  CV -0.08, full -0.11, holdout -0.26. Frozen `tailor_data/systems/cand_fam12_g09_s6` (24 members, override
  gender_agree.w 0.09; verify zip 1e-6), zip `subs/tailor_v9_fam12_g09_s6_full.zip`
  (sha1 05805dabca9049de1e61290f52d8afa0c756d69e).

## CodaBench: p027 = fam12_g09_s6 = 16.71 (relayed by the user 2026-10-31; NEW BEST, p026 16.82)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| CodaBench p027 | 12.70 | 13.66 | 18.94 | 21.53 | 16.71 |
| CodaBench p026 | 13.29 | 13.80 | 18.94 | 21.25 | 16.82 |
| new estimator p027 / p026 | 13.45 / 13.65 | 13.79 / 13.94 | 18.65 / 18.85 | 21.92 / 21.78 | 16.95 / 17.06 |
- Real gain 0.11 = the new estimator's predicted 0.11 (old estimator: 20.66 vs 20.61, wrong direction). The gain is on
  no_gender lists (ng_en -0.59, the gender weight), as predicted; gender lists 0 / +0.28 (estimator: -0.20 / +0.14).
- Frozen `tailor_data/systems/p027_fam12_g09_s6` (renamed from cand_fam12_g09_s6), read-only, `tailor_v2/SYSTEMS.md`.
