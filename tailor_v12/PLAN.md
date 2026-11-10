# tailor_v12 plan (written 2026-11-10; USER: "Write it in tailor v12 plan. then do 1.")

Reference: **p032** = CodaBench **15.74** (12.50 / 12.52 / 17.92 / 20.03), frozen `p032_fam8_pg_s6_flip_conf`,
holdout CV 15.21, new dev estimator full 15.91 (estimator, not CodaBench). Branch `tailor-v12` (from main 07439bd).
Bar (unchanged): new-estimator full-run gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload
candidate; the holdout-run reading must not contradict; both seed halves must point the same way.
Rules as always: every pair scored on its own from fixed models and training-only statistics; no term depends on the
list language (track switches only); no cohort normalisation; no Bengali speech in audio-side training.

## What the earlier phases leave open (tailor_v6-v11 notes)
- Closed: more seeds, new giant face encoders, new head forms (MLP kinds, fusion), loss variants, more data / data
  shares, same-segment pairing (v8), more face views (v11 E), face-age confidence (step 1), more aud24 layers (step 3),
  robust voice pooling (step 7), age-cue caps (v10 step 2: capping hurts, large gaps are the cleanest negatives).
- Open leads: the age cue is the largest single lever (~0.9 estimator points, mostly the gender lists, our worst
  cells); its form is still a hand-set linear penalty. aud24_l12 (paralinguistic) is the most valuable single input on
  dev. Only FLAG-domain data predicts dev; the local CV disagrees with dev on member composition.

## Step 1. Age cue as a fitted likelihood ratio (CPU, ~1 h, no training) -> `llr_age.py`
Today (p032): term = 0.06 x c x (-|g| / 10), g = a_f - a_v (MiVOLO face age minus the calibrated audeering 6-layer
voice age), c = 1 / (1 + (sv / 8)^2), sv = std of the 3 voice-age estimates (aud, aud24, ridge).
New: T = log p(g | same identity) - log p(g | different identities), fitted on TRAINING identities only (the Scorer's
`held` ids excluded, augmented rows excluded); same a_f, a_v and sv as p032, so only the form of the term changes.
- same: g ~ N(alpha + beta a_v, s0^2 + k sv^2) by maximum likelihood on random same-identity (face row, voice row)
  pairs. alpha + beta a_v corrects the voice-age models' pull to the middle; the variance carries the confidence.
- different: g ~ N(m_d, s_d^2) fitted on random different-identity pairs (a function of the gap only, no face prior).
- scale: lambda such that std(lambda T) = std(p032 age term) over all CV trials (fixed rule, no dev reading);
  the same lambda on both tracks (as p032); missing ages -> T = 0. Members, gender cue and flip unchanged.
Fixed before any result:
- PRIMARY: p032 with its age term replaced by lambda T.
- diag a: same variance without sv (homoscedastic): what the confidence part adds.
- diag b: same-identity part only (log N(g | same)), no different-identity term.
- diag c: different = p(a_f) (training face-age density, Gaussian KDE): the textbook ratio, with a face-only prior.
- diag d: PRIMARY with lambda x {0.5, 0.75, 1.25, 1.5} chosen on CV (report only, never selected on dev).
- check: the fitted same-pair gap spread on training pairs vs on CV positives (the ridge age is in-sample on
  training rows, so the training spread may be too narrow).
Only PRIMARY can replace p032 (bar above). If it passes: Scorer option `age_agree.llr` + freeze + verify.

## Step 2. Recording-condition matching, training-only gate first (CPU, ~3-4 h)
Dev positives are most likely a frame and the speech of the same segment, so they share one upload. Speaker encoders
are trained to ignore the channel; aud24 is not (possibly part of its value). Signal-processing features only (no
new models, nothing to declare): audio bandwidth / codec cutoff, SNR, spectral tilt, a reverberation proxy, loudness;
face image blur, JPEG blockiness, noise, brightness, contrast, saturation. A tiny cross-modal model on these alone,
trained and read on training-identity trials; gate: clearly better than chance and adds to p032 on the holdout CV.
Only then the dev estimator. Against: same-segment pairing in training was a tie (tailor_v8). Spirit: it uses the
dataset construction (shared recording); allowed by the rules, but the USER decides, and the paper must say so.

## Step 3. A second paralinguistic voice model as an extra input (GPU, needs a go-ahead)
audeering wav2vec2-large-robust-12-ft-emotion-msp-dim (same pretrained base as aud24, MSP-Podcast fine-tune): one
hidden layer as an extra voice block. Differs from tailor_v11 step 3 (more layers of the same model). Model card,
training data and licence to verify (licence believed non-commercial) and record in docs/declarations.md before use.
Gate: the 8 p032 configs x seeds 0-2 vs p032's half (full gain >= 0.1, CV not worse by > 0.1, holdout not worse).

## Step 4. K-fold validation over the 70 FLAG train ids (GPU, ~2.5 h per candidate)
5 identity folds over all FLAG train ids: an independent FLAG-domain reading (all 70 ids instead of 14) to re-judge
the four "CV better, dev worse" ties (zoom views, no r34, MLP kinds, extra aud24 layers) and to limit dev selection
(p032's composition was chosen ~10 times on dev).

Order: 1, then 2's gate (both CPU), then 3 and 4 only on the user's go-ahead.
Status 2026-11-10 06:35: step 1 NEGATIVE, step 2 gate FAIL (NOTES.md); step 3 code ready, GPU waits for the
user (PC free until 08:00, then again after 17:00).
Status 2026-11-11 03:00: step 3 gate FAIL (audemo_l6 every cell worse); step 4 done, K5 NOT adopted (agrees with
dev on none of 4 candidates). All four steps closed; p032 stays.
