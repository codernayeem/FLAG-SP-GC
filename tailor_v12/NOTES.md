# tailor_v12 notes (plan and fixed rules: PLAN.md)

## Step 1 (2026-11-10): age cue as a fitted likelihood ratio: NEGATIVE
`llr_age.py` (design fixed in PLAN.md before any result), CPU, no training; `runs/llr_age.csv`, `runs/llr_age_fits.json`,
`runs/v12b_1_llr.out`. p032 reconstructed exactly (CV 15.205 / hold 16.71 / full 15.91; the zip through
`ground_truth_v0/new/evaluate_submission.py` reads the same 15.91 and PRIMARY 16.76).
Fits on 49,089 same-identity and 49,085 different-identity training pairs (14,931 ids, held ids and aug rows out):
same gap ~ N(6.41 - 0.177 a_v, 7.21^2 + 3.23 sv^2); different gap ~ N(0.27, 13.99^2). Same-pair gap sd on training
pairs 8.99 y vs 9.74 y on CV positives (sv median 2.17 / 2.15): the in-sample ridge narrows it only a little.
lambda (std match on CV) 0.62; the CV-chosen multiplier would be 1.25.
New estimator, not CodaBench:
| | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p032 (reconstructed) | 15.21 | 16.71 | 15.91 | 12.75 | 12.68 | 17.81 | 20.41 |
| PRIMARY llr (sv in the same-pair variance, gap-only different) | 15.04 | 17.16 | 16.76 | 12.55 | 13.66 | 19.43 | 21.41 |
| diag a: no sv (homoscedastic) | 15.12 | 16.99 | 16.56 | 12.65 | 13.38 | 18.65 | 21.55 |
| diag b: same-identity part only | 15.04 | 16.83 | 16.66 | 12.75 | 13.52 | 19.23 | 21.14 |
| diag c: different = face-age density (KDE) | 15.15 | 17.02 | 16.85 | 13.05 | 13.65 | 18.62 | 22.09 |
| diag d: PRIMARY, lambda x 1.25 (CV-chosen) | 14.87 | 17.07 | 16.65 | 12.85 | 13.36 | 19.26 | 21.14 |
Seed halves, full: 15.98 -> 16.76 (s012), 16.01 -> 16.56 (s345).
- Fails the bar by far: full +0.85, holdout +0.45, both halves, every variant +0.6 to +0.9. The gender cells carry
  the loss (g_en +1.6, g_bn +1.0) and ng_bn +1.0; only ng_en improves (-0.2).
- CV improves (-0.16; -0.33 with the CV-chosen scale) while dev gets much worse: the fifth "CV better, dev worse"
  case, and the largest. The fitted ratio is the right model of the TRAINING domain, not of dev.
- Reading: the Gaussian ratio is quadratic in the gap (flat near 0, steep in the tails); p032's -|g| is linear (it
  penalises small gaps as much per year as large ones). Dev prefers the linear form. Probable cause: on dev the age
  estimates are noisier or shifted (other ethnicity, other recording conditions), so dev positives have more large
  gaps than training positives, and the quadratic tail rejects them; the -0.177 a_v mean correction, fitted on
  training celebrities, may also not hold. Not tested further: fitting the shape to dev would be tuning on dev.
- Closed: the age cue form stays p032's linear, confidence-weighted term (with tailor_v10 step 2: caps hurt, dead
  zone ties, quadratic hurts; the linear form is a local optimum on dev).

## Step 2 (2026-11-10 06:30, USER "Next. Continue."): recording-condition matching, training-only gate (design fixed before results)
`chan_gate.py`, CPU. The local CV cannot test this (its positives pair a voice with a RANDOM face of the same
identity, not its own segment), so the gate uses the FLAG train list: 6,485 listed (voice, face) pairs = same segment,
as dev positives most likely are. No dev or CV data is read.
- Features, signal processing only, nothing learned: audio (16 kHz wav) frame-energy percentiles and range, long-term
  spectrum shape of all frames and of the quietest 20% (noise), high-band ratios, flatness, clipping; face jpg: channel
  means / stds, saturation, value, border-region colour, blur (Laplacian variance), JPEG 8x8 blockiness, high-pass
  noise, high-frequency energy ratio, JPEG quantisation sum.
- Model: logistic regression on standardised features + their face x audio outer product (C 0.1), positives = listed
  pairs, negatives = 4 random other-identity voices per pair, trained on 4 of 5 identity folds (70 ids), scored on the
  5th; folds pooled.
- Test trials per held fold: positives = listed pairs; negatives = other-identity voices, any gender (ng) and same
  gender (g); control = same identity, other segment (a face of another listed pair of the same id).
- Gate: pooled EER <= 40 on both ng and g -> step 2b (complementarity with p032 on held-out FLAG ids, after the 17:00
  restart). Report the control too: same-segment vs same-identity-other-segment EER near 50 = identity only, far
  below 50 = recording-level signal.

### Step 2 gate result (2026-11-10 06:32, `runs/chan_gate.csv`, `runs/v12b_2_chan.out`): FAIL, line closed
6,485 listed pairs (paths; 59 audio and 19 face features; the JPEG quantisation sum is 369 on every face = one
encoder setting, dropped). Pooled over 5 identity folds (70 ids), EER of the signal-processing model alone:
| | ng (other id) | g (other id, same gender) | control (own segment vs same id, other segment) |
|---|---:|---:|---:|
| pooled | 45.85 | 48.43 | 49.82 |
| folds | 42.96-48.18 | 46.24-50.04 | 48.96-50.57 |
- Far from the 40 gate. The little signal there is sits on the no_gender track (45.9) and nearly vanishes within a
  gender (48.4): it is mostly gender (pitch, colour), not recording condition.
- The control is at chance: these features do not tell a frame's own segment from another segment of the same person.
  (Caveat: control negatives are other paths of the same id, and the list reuses a segment under several paths
  (6,485 paths, 4,029 unique wavs), so a few control negatives are the same segment; that cannot pull a real
  recording signal to 49.8.) FLAG crops are re-encoded with one JPEG setting and the audio is clean 16 kHz: the
  organisers' preparation seems to remove the recording traces this step looked for. Consistent with tailor_v8
  (same-segment pairing: a tie). Step 2b not run.

## Step 3 (prepared 2026-11-10 06:35; GPU NOT started, waits for the USER's go-ahead after 17:00): emotion-model voice block
Model card checked (https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim @
6eba34a2485ea31cb03600241787c3a5edab8626): CC-BY-NC-SA-4.0, research only; fine-tuned on MSP-Podcast v1.7 (English)
from facebook/wav2vec2-large-robust (Libri-Light, CommonVoice, Switchboard, Fisher), the same base as the aud6 /
aud24 models already in use (CommonVoice pretraining allowed by the FAQ); 24 -> 12 layers before fine-tuning. Goes into
docs/declarations.md at the first extraction.
Code ready: pass `vgen7` (`tailor_v0/tailor/voice_general.py` VoiceEmotionGPU, wired in `tailor/extract.py`):
`audemo_l6`, `audemo_l12` = masked mean of hidden_states[6] / [12], same input handling as vgen2; external sources
only after their voice (LID) pass, so no Bengali. Tests pass (264); no GPU smoke run yet.
Run order (one GPU job, nice): `--limit 64` smoke on challenge, then every source in the p032 snapshot, finalize_vgen7.
Fixed before results: PRIMARY = the 8 p032 configs with voice = p032's 5 blocks + audemo_l6 (middle layer, by
analogy with aud24_l12, which beat the last aud24 layer), seeds 0-2, holdout + full, flip, p032 scoring. Gate vs
p032's seed-0-2 half (CV 15.12 / hold 16.66 / full 15.98): full gain >= 0.1, CV not worse by > 0.1, holdout not
worse -> seeds 3-5 and the 6-seed bar. audemo_l12 is extracted too but only tested if PRIMARY fails with a split
reading (report only).
Extraction run 1 (2026-11-10 06:39-07:51, `sweeps/v12b_3_vgen7.sh`, log `runs/v12b_3_vgen7.out`, deadline 07:50):
10 of 16 sources done and finalized (challenge, mavv1, mavv2, voxblink2, vox2test, vox1test, nym_aug_voices,
train_shift, vox2dev_1, vox2dev_2); vox2dev_3 stopped by the deadline (SIGINT left the decode workers waiting, KILL
after the 60 s grace, 07:51:00); its finished parts are kept. challenge check: 7,541 rows = the aud24_l12 sha1 set,
no NaN / zero / duplicate rows; voice-voice EER on FLAG train ids audemo_l6 16.7, audemo_l12 27.9, aud24_l12 15.7.
~100 clips/s, ~15 min per vox2dev part. Resume: `DEADLINE="<date> <time>" tailor_v12/sweeps/v12b_3_vgen7.sh`.
Extraction run 2 (2026-11-10 17:59-18:48): the other 6 sources; ALLDONE, 16 / 16 sources. Coverage vs aud24_l12: equal in
every source except voxblink2 (53,105 vs 53,106: one clip, te/id022454/PsoKIvmArZQ_16.36, no error recorded; handled
by tv1.data.gather as a zero block in that encoder only, the known VoxBlink2 file-name case, limit 1 in 10,000).
Gate training started 18:48 (`sweeps/v12b_3_emo6.sh`, log `runs/v12b_3_emo6.out`; evaluation `emo.py`).

### Step 3 gate result (2026-11-10 19:42, `emo.py`, `runs/emo.csv`, `runs/v12b_3_emo6.out`): FAIL, closed
16 runs (8 configs x holdout + full, seeds 0-2, flip), 18:48-19:42. New estimator, not CodaBench:
| seeds 0-2 | configs | CV | hold | full | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p032 half | 8 | 15.12 | 16.66 | 15.98 | 12.65 | 12.54 | 18.02 | 20.73 |
| NEW emo6 (+ audemo_l6) | 8 | 15.16 | 16.84 | 16.70 | 13.33 | 13.36 | 18.44 | 21.64 |
| diag: old + new | 16 | 15.06 | 16.57 | 16.51 | 13.14 | 13.22 | 18.44 | 21.23 |
- Gate fails on every reading: full +0.71, holdout +0.18, CV +0.04; every cell worse (Bangla most: ng_bn +0.83,
  g_bn +0.91). Seeds 3-5 not trained.
- Same picture as tailor_v11 step 3 (aud24_l6 + l18: full +0.78): a second paralinguistic block next to aud24_l12
  costs dev accuracy. aud24_l12's value is not "paralinguistic features in general"; adding more of that kind dilutes
  it. The voice input set of p032 stays.

## Step 4 (2026-11-10 19:55, USER "do the step 4 ig if nothing else to do now"): K-fold validation over the 70 FLAG ids
Design fixed before any fold run. Question: does a FLAG-domain reading over ALL 70 FLAG train ids rank member changes
the way dev does, where the current CV (14 FLAG ids + MAV cells) did not?
- Folds (`tv1.split.holdout_ids(seed, fold)`, opt-in `split_fold` in tv2.run; tests/test_flag_folds.py): fold 0 = the
  existing 14 held FLAG ids, folds 1-4 = the other 56, gender-stratified (14 ids each, 8 m / 6 f). The external held
  ids (MAV, VoxCeleb2, VoxBlink2) stay those of split seed 0 in every fold. Holdout runs only; fold 0 reuses the
  existing holdout runs, folds 1-4 retrain each config unchanged except `split_fold` (`sweeps/v12b_4_kfold.sh`).
- Candidates (seed-0-2 halves, 8 configs each unless noted): p032 (ref); nor34 (no wespeaker_r34); p032 + 3 MLP kinds
  (14 configs, only the 6 new configs retrained); al618 (+ aud24_l6/l18); emo6 (+ audemo_l6).
- Scoring: members' plain cv_sim (no flip, same for all candidates), equal mean, p032 cues (gender w 0.09 on no_gender,
  age x voice-age confidence s0 8), cue statistics per fold from that fold's training ids (`kfold.py`).
- Reading K5 = mean over the 5 folds of mean(flag_heard/no_gender, flag_heard/gender) EER; also per fold, pooled,
  and the usual cv_overall on fold 0.
- Known dev answers (new estimator, seed-0-2 halves, full runs; not CodaBench): p032 15.98; nor34 16.23
  (6-seed: +0.19 vs p032); MLP kinds +0.38 (6 seeds); al618 16.77; emo6 16.70: dev says p032 is best of all five.
  The current CV said nor34, MLP kinds and al618 were BETTER than p032.
- Adoption rule: K5 becomes a second local check next to CV if it ranks p032 ahead of at least 3 of the 4
  candidates with gaps above its own fold noise (sd of the per-fold differences / sqrt(5)), including at least 2 of
  the 3 cases where CV disagreed with dev. Otherwise not adopted. Report only; nothing here selects a system.
- AMENDMENT (2026-11-10 19:58, before any fold result; replaces the two bullets "Known dev answers" and "Adoption
  rule" above): the dev numbers quoted there come from different scorings (e.g. nor34's seed-0-2 half read 0.10 BETTER
  than p031 on dev, not worse). Dev readings are computed in kfold.py on one basis: seed-0-2 full runs, flip, p032
  scoring, new estimator (not CodaBench). The CV sign = fold-0 cv_overall difference vs p032.
  Adoption rule: K5 (difference vs p032 beyond its fold noise, se = sd of the per-fold differences / sqrt(5)) must
  have dev's sign for at least 3 of the 4 candidates, and dev's sign on at least 2 (or all, if fewer) of the candidates
  where the fold-0 CV has the wrong sign; then it becomes a second local check next to CV, else not adopted.
  Report only; nothing here selects a system.

### Step 4 result (2026-11-11 02:59; sweep 19:52-02:56, 152 fold runs; `runs/kfold.csv`, `runs/kfold_folds.csv`)
K5 = mean over 5 folds of the two FLAG-cell EERs (local). Dev = new estimator, not CodaBench (seed-0-2 full, flip,
p032 scoring). CV = fold-0 cv_overall.

| cand | K5 | vs p032 | se | folds worse | pooled | CV fold 0 | dev | dev vs p032 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p032 | 19.32 | | | | 19.11 | 15.16 | 15.98 | |
| nor34 | 19.16 | -0.16 | 0.09 | 2 | 18.96 | 14.94 | 16.12 | +0.14 |
| mlpk | 19.46 | +0.14 | 0.15 | 3 | 19.29 | 14.95 | 16.25 | +0.27 |
| emo6 | 19.33 | +0.01 | 0.23 | 3 | 18.93 | 15.09 | 16.70 | +0.71 |
| al618 | 19.09 | -0.22 | 0.20 | 2 | 18.89 | 15.03 | 16.77 | +0.78 |

Per-fold FLAG mean of p032: 14.69 / 23.50 / 20.98 / 15.82 / 21.60 (fold 0 = the old CV ids is the easiest).
- Dev says p032 beats all four; the fold-0 CV has the wrong sign on all four. K5 has dev's sign beyond se on none:
  it sides with CV on nor34 and al618 (better, -0.16 / -0.22), ties emo6 (+0.01 vs dev +0.71), and gets mlpk's sign
  only inside its noise (+0.14, se 0.15). ADOPTION RULE: NOT adopted.
- Reading: the disagreement between local CV and dev on member composition is not a small-sample effect of 14 FLAG
  ids. With all 70 English FLAG ids held out in turn, the FLAG domain still prefers the changes dev rejects. What
  makes a member change hurt on dev lies in what the FLAG train ids do not cover (the Bangla lists, the dev
  identities), so the dev estimator stays the only useful judge of member choices; the local CV stays a sanity check.
  The fold spread (14.7 to 23.5 on p032) also shows that 14-id FLAG readings vary by +-4 points with the id draw.
