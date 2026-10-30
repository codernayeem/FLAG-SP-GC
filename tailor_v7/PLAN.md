# tailor_v7 plan (started 2026-10-25, USER: "Go" on items 2 and 3 of the "completely new" list)

Start point: p024 (`p024_fam6_d1_siglip_full_ageall`, CV 15.64, estimator 21.00; awaits CodaBench). Rules:
`docs/compliance.md` (no score normalisation, no language-dependent term, no test statistics). Item 1 of the list
(frozen Bengali-trained speech foundation encoders) waits for a USER DECISION; nothing here uses them.
Runs: `TV_ROOT=tailor_v6` training code, outputs `tailor_v7/`, one GPU process.

## E5. Pitch / vocal-tract cue (item 3), `e5_pitch.py`
Explicit, interpretable cue next to the age cue for the hardest negatives (same gender, similar age; ~28% EER).
Voice: Praat median F0 (semitones), apparent vocal-tract length from the formant spacing. Face: ridge from the
p024 face embeddings to the identity-mean voice value, training ids only. Term -|pred - measured| / train residual sd,
same on every list; weight on local CV; one estimator call per variant.
Rule (fixed before the run, as E1): estimator >= 0.35 better than p024 and CV not worse by > 0.10.
Risk noted before the run: the face side comes from our own training data (no external knowledge as for age), so the
head may already have learned it; and pitch can shift with language as the age cue did on Bangla.

## E6. New encoders (item 2), `extract_e6.sh`
tailor_v6 E4: image-text face models and many-speaker speaker-ID voice models carry the most information beyond
gender and age. New, never tried:
- faces (pass `fgen3`): PE-Core L/14 336 (Meta 2025), DFN5B-CLIP ViT-H/14, MetaCLIP 2 worldwide ViT-H/14
  (non-English web data: more faces from outside the English-speaking web);
- voice (pass `vgen4`): ReDimNet M (VoxBlink2 + VoxCeleb2 + CN-Celeb, different architecture), voice-voice EER on
  FLAG train 3.00 (vb2_samr100 3.02, r293 4.16).
Step 1: E4 probes (one encoder swapped / added, `tailor_v6/sweeps/e4_probe.sh` recipe), CV + one-head estimator +
matched-negative EER. Step 2: only an encoder that passes (CV >= 0.2 better, estimator not worse by > 0.35) goes into a
full 4-member family vs e_s2 (= p024 retrained). A family replaces p024 only with CV and estimator both better
(estimator gap > 0.35). New encoders need the `fgen3` / `vgen4` passes in `tv2.evallists` before any freeze.
