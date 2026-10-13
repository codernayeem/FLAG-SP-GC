# tailor_v3: target-region training data (closed 2026-10-09)

Same code as tailor_v2 (`tv2.run`, `tv2.family`, `tv2.system`, ...) run with `TV_ROOT=tailor_v3`; this folder holds
the plan, notes, sweeps and results of the South Asian data phase. Successor: `tailor_v4/` (starts when the VoxBlink2
fetch has collected many more South Asian speakers).

## Result
| System | CodaBench | ng_en | ng_bn | g_en | g_bn | EST | holdout CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| p016 (tailor_v2 start point) | 19.90 | 16.27 | 15.65 | 23.42 | 24.25 | 23.23 | 17.88 |
| p017 `p017_fam6_sa20_full` (South Asian share 0.2) | 18.63 | 14.68 | 15.08 | 21.18 | 23.57 | 22.24 | 16.95 |
| p018 `p018_fam6_l85_full` (+ two-phase sampling) | n/a | | | | | 21.71 | 16.85 |
| **p019 `p019_fam6_s1sp50_full`** (+ VoxBlink2 snapshot s1, split groups) | **17.90** | 14.09 | 15.22 | 19.14 | 23.16 | 21.39 | 16.69 |

EST = estimator (not CodaBench); it is 3.5 to 3.6 points pessimistic on these systems, ranking correct. How each
system was made, rescore and scoring of new lists: `tailor_v2/SYSTEMS.md`. Zips: `subs/tailor_v2_fam6_sa20_full.zip`
(p017), `subs/tailor_v3_fam6_l85_full.zip` (p018), `subs/tailor_v3_fam6_s1sp50_full.zip` (p019).

## What moved (tables in `NOTES.md` and `tailor_v2/NOTES.md` phase 5)
- South Asian training identities are the lever: 608 South Asian VoxBlink2 speakers beat 608 random ones by CV 1.2.
  As their own batch share (`train.id_groups`, share 0.2): p017, EST -1.0 vs p016.
- Two-phase sampling (`train.late`): the last 15% of steps draw South Asian 0.5 / FLAG 0.3: p018, EST -0.5.
- More South Asian VoxBlink2 speakers (1,697 vs 608) help only in their own group (`savb`) next to the 455 South
  Asian VoxCeleb2 dev ids (`sa`), 50/50: p019, EST -0.3, CV -0.16. One merged group dilutes the VoxCeleb2 ids
  (sampling is uniform over identities inside a group) and is worse.

## What did not move (do not repeat without a new reason)
- Head settings under the new recipe: tau, dim, input dropout, lr, batch, wd, longer training: ties at family level.
- Scoring cue weights: defaults stay (age 0.06, gender_agree 0.03). The age cue hurts Bangla no_gender (17.50
  without vs 18.92 with on the estimator): a per-language weight is open, needs a user decision (dev-only tuning).
- New encoder heads (SigLIP2, CLIP-H, AdaFace, CLIP-L + CLIP-H, WavLM-SV, ECAPA-org) and extended families: the 4-head
  ensemble is saturated at about 16.8 holdout CV.
- MAV-Celeb v1/v2 ids in the South Asian group, VoxBlink2-only South Asian group, plain bigger VoxBlink2 share.

## Files
- `PLAN.md` (stages), `NOTES.md` (all tables), `probe.py` (2-head probe sweep driver, summary `probe_summary.csv`),
  `configs/head_a.yaml`, `head_b.yaml`, `sweeps/` (n1-n8 night 1, s1-s3 snapshot s1), `results.csv` (every run).
- Id sets: `tailor_data/work/idsets/` (`southasia_all.txt` for p017/p018; `vox2dev_southasia.txt` +
  `vb2_southasia_s1.txt` for p019; copies inside each frozen system).
- Run dirs `runs/` are git-ignored; submitted systems are frozen in `tailor_data/systems/` (+ password zip on E:).
