# Eval-phase plan (P10), pre-registered

Written before the eval lists arrive (11 Nov). It is not changed after the lists are released,
except to record what was uploaded. Eval phase budget: 15 submissions in total.

## Rules
- Nothing is tuned on eval. Every system below is fixed from local CV and the progress phase.
- The frozen pipeline is `frozen_manifest.json` (run dirs, their files and sha1s, the index, the
  encoders, the backend, the git sha), written by `python -m flag.eval_phase freeze --runs ...`
  and tagged `eval-freeze`. `flag.eval_phase` re-checks every hash before scoring.
- Each zip passes `python -m flag.eval_phase check` (sign, completeness, order, NaN, layout,
  counts, face fallback rate) before upload. Any FAIL item means no upload.
- The human uploads. The ledger records each upload with phase `eval`; no leaderboard number is
  written anywhere except the ledger, and only after the human has seen it.

## Before 11 Nov
1. `python -m flag.eval_phase dry-run --dev-root <dev dir> --run <best run>` passes: the eval path
   on shuffled dev lists reproduces the dev zip bit for bit.
2. SCORE_SIGN is set and the direction-check rows are in the ledger with dev results.
3. Freeze E1 to E5 (one manifest each), commit the manifests, run `git tag eval-freeze`.

## On 11 Nov
1. `python -m flag.eval_phase --eval-dir <eval dir> --pipeline <manifest> --dry-run` for E1.
   This validates the lists (same parser as dev, fails on any schema change) and prints the
   Kaggle commands for face and voice files not in the feature caches.
2. Run those extraction jobs, pull the features, then run without `--dry-run` for E1 to E5.
3. `check` each zip with the faces report from the extraction job, then upload in order E1 to E5.

## Entries
| Id | System | Purpose |
|----|--------|---------|
| E1 | Frozen best system (primary) | The submission we stand behind |
| E2 | E1 with a different seed set for the final models | Seed variance of E1 |
| E3 | E1 without Tier A steps (no per-list normalisation, no AS-norm, no smoothing) | Holds if Tier A is ruled out; measures its effect |
| E4 | Best single model, no fusion | Fusion gain on unseen identities |
| E5 | Per-condition selection variant (best system per list chosen on local CV) | Tests per-condition selection |
| E6 to E15 | Reserve (10) | Resubmission after an upload or format failure only; no new systems |

If Tier A is still off when the lists arrive, E1 and E3 coincide; E3 is then not uploaded and its
slot joins the reserve.

## Final choice rule (decided now)
The primary (final) submission is E1, unless E1 fails validation or the risk checklist. In that
case the primary is the first of E3, E4, E2 (in that order) that passes. The eval scores of E2 to
E5 are never used to replace E1.
