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
