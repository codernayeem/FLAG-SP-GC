# tailor_v4: retrain on a large South Asian VoxBlink2 snapshot (planned 2026-10-09, not started)

Start point: p019 (`tailor_v2/SYSTEMS.md`), CodaBench 17.90, estimator 21.39, holdout CV 16.69. Summary of how we got
there: `tailor_v3/README.md`. User goal: estimator < 20 (about CodaBench 16.5).

## When to start (USER DECISION 2026-10-09: "run after we have a very good amount of VoxBlink2")
- The fetch (`tailor_v0/youtube_supervisor.sh`, South Asian language folders first, cap 6 clips per speaker, no
  Bengali) keeps running. Status any time: `python tailor_v4/snapshot.py`.
- 2026-10-09 12:15: 1,878 South Asian VoxBlink2 speakers embedded (3.3 clips each); p019 used 1,697. The metadata
  holds about 7,700 South Asian speakers (608 + 7,152 queued on 2026-10-09); the fetch adds about 450 clips/h when
  YouTube does not throttle it.
- Proposed trigger: at least 4,000 South Asian speakers embedded (more than twice snapshot s1), or the user's call.

## Stages
1. Snapshot s2 between two supervisor rounds: `python tailor_v4/snapshot.py s2` (prints `rows_snapshot`, writes
   `idsets/vb2_southasia_s2.txt`; id sets are write-once). Work with `TV_ROOT=tailor_v4` (own runs/ and results.csv;
   copy `tailor_v3/probe.py` and the probe head configs, pointing them at s2).
2. Probe sweep (2-head family, seeds 0-2, then confirm with seeds 10-14). Baseline: p019 recipe on s2 (`sa` =
   `vox2dev_southasia.txt`, `savb` = `vb2_southasia_s2.txt`, 50/50). With `savb` several times larger, test the group
   balance again (sa/savb 50/50, 40/60, 30/70) and per-clip sampling inside `savb` (`within: rows`) once speakers
   have more clips.
3. Full family (`tailor_v3/sweeps/s3_family.sh` pattern: holdout twin -> CV, all identities -> EST). If it beats p019
   on both: freeze (`tv2.system freeze` + `verify`), password zip on E: (password from the user, never stored),
   ledger p020, zip to the user for CodaBench.

## Other levers (not part of the trigger; each needs a go from the user)
- Per-language age cue: the age cue hurts Bangla no_gender (estimator 17.50 without vs 18.92 with); one fixed rule
  (age cue off on Bangla lists, list metadata only). Can only be checked on the 30 dev identities: overfitting risk.
- More face frames per clip for the South Asian identities (VoxCeleb2 + VoxBlink2 give one frame per clip now).
- Raise the fetch cap to 10 clips per speaker after the breadth pass.

## Rules (unchanged)
CV and estimator side by side, a variant must win on both; no Tier A or B; no Bengali speech in training; a snapshot
stays fixed for a whole stage; commit only after a big result or a big cleanup.
