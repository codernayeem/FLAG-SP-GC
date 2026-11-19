# Model selection study (training-data validation only)

Written 2026-11-19 before any run of this study. Code: `core.py` (trainer = fvmatch.train.fit with per-encoder
banks), `forward.py` (encoder selection), `hp.py` (hyperparameters), `report.py`. Results: `results/*.csv`.
final_sub is used read-only (rows, validation ids and lists, scorer, model, loss); nothing in it is changed.

## Validation set (unchanged)
fvmatch.split: 502 held-out training identities (14 FLAG, 12 MAV v1, 16 MAV v2, 10 MAV v3, 300 VoxCeleb2 dev,
150 VoxBlink2), 240 lists (FLAG / MAV-Celeb / VoxCeleb2 dev / VoxBlink2 x heard / unheard x 2 tracks x 20 lists x 200
pairs). Metric: `mean` = mean over the two tracks of (mean of heard group EERs, mean of unheard group EERs), as in
fvmatch.validate.summary. Every model is trained with the 502 identities left out.

## Fixed (design choices, not selected here)
1000 updates of a 4000-step cosine schedule (early stop against overfitting), warm-up 200, AdamW wd 1e-4,
same-gender loss weight 1.0, hard batches 0.35 x 64 ids (mined with facenet + wespeaker_r293 centroids for every
combination), data shares of configs/system.yaml, scoring cues of configs/system.yaml.

## Stage E: encoder selection (greedy forward, one modality at a time)
- Pools: 19 face encoders, 19 voice encoders (every encoder extracted for all training sources; `core.py`).
- Face selection: voice set = system's 8 voice encoders. Voice selection: face set = system's 6 face encoders.
- Step s: every remaining candidate is added to the current set and trained with seed 0; the 3 best on seed 0 are
  also trained with seeds 1 and 2; the step's winner = lowest 3-seed mean. Steps: face up to 8, voice up to 9.
- Set size: the smallest set on the path whose 3-seed mean is within 0.10 of the best 3-seed mean on the path
  (0.10 ~ one standard error of a 3-seed mean; seed std 0.17 in the config study).
- Reference: the system's sets, seeds 0-2.

## Stage H: hyperparameters (system encoders)
- Factorial batch {256, 512, 1024} x embedding size {128, 256, 512} x temperature {0.03, 0.05, 0.07}, seeds 0-2.
- At the best factorial cell: learning rate {3e-4, 1e-3, 3e-3} x input dropout {0.6, 0.7, 0.8}, seeds 0-2.
- Pick = lowest 3-seed mean; cells within 0.10 of it are reported as ties.

## Stage J: joint check
Selected face set + selected voice set + selected hyperparameters, seeds 0-4, against the system configuration
with seeds 0-4. Reported as is, whatever it shows.
