# Frozen systems (how each submitted system was made, and how to score new data with it)

Code: `tv2/system.py`. A system is write-once in `tailor_data/systems/<name>/` (read-only, local only). The off-disk
copy is an AES-256 password zip `E:\FLAG27_archive\systems\<name>.zip` (delete-protected; open with 7-Zip; password
held by the user, not stored here). Contents: `system.json` (members per track, configs, file
sha256, git sha, row snapshot), and per member `seed<k>.pt` (trained head) + `seed<k>_stats.npz` (frozen scoring
statistics from training rows: gender directions, voice-to-face age calibration).

## RULE (USER DECISION 2026-10-25): no list-language switch, no cohort normalisation
p022 and p023 apply the age cue only on English lists. That reads test-list information and could count as a
"test-specific decision rule" under the official FAQ (`docs/organiser_faq_2026-10.md`, `docs/compliance.md`), so it is
dropped: `tv1.score.Scorer` and `tv2.system.frozen_scorer` refuse `age_agree.langs` and `asnorm`. p022 and p023 are
kept only as history; to reproduce them set `TV_LEGACY_SCORING=1`. Never submit them again; use p024.
`tv2.system.score` now reads each member's frozen score config (system.json), not the checkpoint's training config.

## p032_fam8_pg_s6_flip_conf (was cand_p031_conf) = p031 + age-cue confidence weighting (CodaBench 15.74, BEST; 2026-11-08)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-11-08) | **12.50** | **12.52** | **17.92** | **20.03** | **15.74** |
| new dev estimator `ground_truth_v0/new` (not CodaBench) | 12.75 | 12.68 | 17.81 | 20.41 | 15.91 |
| p031 CodaBench | 12.30 | 12.94 | 17.92 | 20.71 | 15.97 |
- Real gain 0.23 over p031 (estimator predicted 0.27); per cell the estimator predicted the pattern: ng_en +0.20 (real
  +0.20), ng_bn -0.54 (-0.42), g_en -0.02 (0.00), g_bn -0.73 (-0.68). Frozen 2026-11-03 as `cand_p031_conf`,
  renamed 2026-11-08 to `p032_fam8_pg_s6_flip_conf` (system.json name updated, `renamed_from` added); eval lists:
  `python -m tv2.evallists extract NAME --system p032_fam8_pg_s6_flip_conf`, then score (flip extraction as p031).
  Archived on E: 2026-11-08 by USER REQUEST: `E:\FLAG27_archive\systems\p032_fam8_pg_s6_flip_conf.zip` (AES-256,
  1.39 GB, 120 files, made by the user with `tailor_data/archive_stage/archive_p032.sh`: test, extract-compare, copy),
  sha256 5740f52aa3b1d10c8eb788cc75d1f74078c8723e1359b1f627dff46b089fdf06 (E: copy re-checked). Holds the frozen
  system, `idsets/`, `submission/`, `p031/` (p031's system.json and uploaded zip: same 16 members) and
  `ARCHIVE_NOTE.txt`; staged copies deleted. Code: git e97904b.
- p031 + the age-cue confidence weighting of p028 (`age_agree.conf.s0 8`), cue weights unchanged (age 0.06 both tracks,
  gender 0.09 no_gender). `score_override {gender_agree: {w: 0.09}, age_agree: {conf: {s0: 8}}}`, `face_flip`, same
  members and snapshot as p031. New dev estimator full 15.91 (p031 16.18; ng_en 12.75, ng_bn 12.68, g_en 17.81,
  g_bn 20.41), holdout CV 15.21 (15.16). Post hoc (1 of 3 diagnostics of tailor_v11 step A); full-run gain on both
  seed halves (-0.34, -0.27), holdout runs mixed (-0.10, +0.20); gain only on Bangla lists (`tailor_v11/NOTES.md`).
- Made by `tailor_v11/sweeps/v11_a_conf_freeze.sh` (CPU); verified vs `tailor_v11/runs/a_p031_conf_full.zip` (diff
  1e-6). Zip `subs/tailor_v11_p031_conf_full.zip` (sha1 b2a550a68de53f9c7d117981f1c2faeeb756a11f). Eval path as p031.

## p031_fam8_pg_s6_flip = p030 + face flip averaging (CodaBench 15.97, BEST; 2026-11-03; frozen 2026-11-03)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-11-03) | **12.30** | **12.94** | **17.92** | **20.71** | **15.97** |
| new dev estimator `ground_truth_v0/new` (not CodaBench) | 12.55 | 13.22 | 17.83 | 21.14 | 16.18 |
| p030 CodaBench | 12.70 | 13.23 | 18.13 | 20.84 | 16.22 |
- Same 16 member runs, checkpoints and scoring as p030; only the face inputs change at scoring time: every face encoder
  block = L2(L2(e(x)) + L2(e(flip x))) (arcface_r100 cache is flip-averaged already). Nothing is fitted; each pair is
  scored on its own. Real CodaBench gain 0.25 over p030 (estimator predicted 0.23), all four cells better. tailor_v10
  step 8 had judged the flip gain mostly threshold noise (per seed half -0.06/-0.07); CodaBench says it is real.
- Zip: `subs/tailor_v10_fam8_pg_s6_flip_full.zip` (sha1 d66d97e4386361d3394058866f147ee577c99e40), written by
  `tailor_v10/flip_zip.py` from the `*_full_flipb` runs (`tailor_v10/flip_score.py --p029`); flipped embeddings in
  `tailor_data/work/flip/<source>/<encoder>/` (`tailor_v10/flip_extract.py`, parity 1.0000 on unflipped inputs).
- **Frozen** 2026-11-03 (tailor_v11 step 0, `tailor_v11/sweeps/v11_s0_freeze.sh`, CPU + GPU dry run) as
  `p031_fam8_pg_s6_flip`: p030's 16 member runs, snapshot and `score_override {gender_agree: {w: 0.09}}`, plus
  `"face_flip": true` (`tv2.system freeze --face-flip`; flip logic in `tv2/flip.py`). Verified: zip diff 1e-6; the 12
  members with a `_flipb` twin within 2.1e-7 (the 4 g_peg seeds 0-2 members have their twin under the g09 rescore
  name). 1.5 GB. Read-only.
- Eval path (new lists): `python -m tv2.evallists extract NAME --system p031_fam8_pg_s6_flip` = the tailor_v0 passes
  plus `tv2.flip extract/check` (mirrored faces for facenet, clip_vitl14, vggface_fc7, clip_vith14, farl_b16,
  pe_core_l14, pe_core_g14, metaclip2_g14; GPU about 15 min for 4,444 faces); `tv2.system score` refuses if a face
  lacks its mirrored embedding. Dev dry run (`lists_devdry`, mirrored faces extracted from the list files): max
  |score diff| vs the zip 8.4e-4 (extraction jitter, p026: 7.6e-4), estimator cells identical (16.18).

## p030_fam8_pg_s6 (p029 without the e_s2 members: 16 members, 48 heads; CodaBench 16.22, superseded by p031; 2026-11-03)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-11-03) | **12.70** | **13.23** | **18.13** | **20.84** | **16.22** |
| new dev estimator `ground_truth_v0/new` (not CodaBench) | 12.75 | 13.66 | 18.02 | 21.23 | 16.41 |
| p029 on the same estimator | 12.94 | 13.51 | 18.42 | 21.54 | 16.60 |
- Holdout CV 15.17 (p029 15.09); holdout-run zip on the new estimator 16.76 (p029 17.03). Gain 0.19 with CV within 0.1
  = upload candidate. Found post-hoc in the seed study (`tailor_v10/seeds.py`, best of 3 variant drops); the gain holds
  on both seed halves (0-2: 16.40 vs 16.59; 3-5: 16.34 vs 16.72).
- Real CodaBench gain 0.14 over p029 (16.36 -> 16.22; predicted 0.19); estimator vs CodaBench -0.19. Gain only on the
  gender lists (g_en -0.40, g_bn -0.14; no_gender cells identical). Was `cand_fam8_pg_s6` (system renamed
  2026-11-03, system.json name updated). Not archived on E: (gain under 1 point).
- Zip: `subs/tailor_v10_fam8_pg_s6_full.zip` (sha1 9b3c4aff7b00a858aca5775dcf39308012f61e15).
- Members: 16 full runs = 4 kinds x {g_peg, g_pemg} x seeds {0-2, 3-5}. The seeds 0-2 g_peg members are the original
  `*_g_peg_full` runs (the `*_g_peg_g09_full` rescore copies have no checkpoints); the system override
  `{gender_agree: {w: 0.09}}` gives them the p029 scoring. Snapshot voxblink2 voice 32326 / face 32569.
- Made by `tailor_v10/sweeps/v10_drop_freeze.sh` (CPU). Verified: zip diff 1e-6; members within 1.4e-7, except the 4
  g_peg seeds 0-2 members (0.06 on no_gender rows: the override, as p027). 1.5 GB. Read-only.
- Eval path: as p029 (fgen3, fgen4, fgen5).

## p029_fam12_pemg_s6 (p027 with MetaCLIP2-G members in place of MetaCLIP2-H; CodaBench 16.36, superseded by p030; 2026-11-03)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-11-03) | **12.70** | **13.23** | **18.53** | **20.98** | **16.36** |
| new dev estimator `ground_truth_v0/new` (not CodaBench) | 12.94 | 13.51 | 18.42 | 21.54 | 16.60 |
| p027 on the same estimator | 13.45 | 13.79 | 18.65 | 21.92 | 16.95 |
- Holdout CV 15.09 (p027 15.22); old estimator 20.21 (p027 20.66). Gain 0.35 on the new estimator = replacement bar.
  Real CodaBench gain 0.35 (16.71 -> 16.36), as predicted; estimator vs CodaBench -0.24.
- Zip: `subs/tailor_v10_fam12_pemg_s6_full.zip` (sha1 3a25931e482a592f5a73c021692a19a10e0ed7c6).
- Members: 24 full runs = 4 kinds x {e_s2, g_peg, g_pemg} x seeds {0-2, 3-5}; g_pemg = each g_pemc config with
  `metaclip2_vith14` -> `metaclip2_g14` (pass fgen5) and gender_agree.w 0.09. Snapshot voxblink2 voice 32326 / face
  32569 as p027. Scoring: p027 (`score_override {gender_agree: {w: 0.09}}`), no agecon (a tie on this family).
- Made by `tailor_v10/sweeps/v10_mc2g.sh` (fgen5 + seeds 0-2), `v10_pemg_s345.sh` (seeds 3-5), frozen on CPU by
  `v10_pemg_freeze.sh` as cand_fam12_pemg_s6, renamed after CodaBench (system.json name updated); verified: members max
  diff 1.4e-7, zip diff 1e-6. Read-only.
- Archived on E: 2026-11-03 by USER REQUEST: `E:\FLAG27_archive\systems\p029_fam12_pemg_s6.zip` (AES-256, 2.0 GB, made
  by the user with `tailor_data/archive_stage/archive_p029.sh`: test, extract-compare of 174 files, copy), sha256
  f2031a0cfe56c7dce6c30a5dfe4403049c3366f251382d7eed698f822520b017 (E: copy re-checked). Holds the frozen system,
  `idsets/`, `submission/` and `ARCHIVE_NOTE.txt`; staged copies deleted. Code is git cb7d5ef + uncommitted tailor_v10.
- Eval path: as p027 + pass fgen5 (`metaclip2_g14`) on the new face lists (`tailor.extract <src> --pass fgen5`, then
  `finalize_fgen5`) before tv2.evallists scores them.

## p028_fam12_g09_s6_agecon (p027 members + confidence-weighted age cue; CodaBench 16.53, superseded by p029; 2026-11-01)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-11-03) | **12.70** | **13.37** | **18.53** | **21.53** | **16.53** |
| new dev estimator `ground_truth_v0/new` (not CodaBench) | 12.94 | 13.65 | 18.44 | 21.78 | 16.70 |
| p027 on the same estimator | 13.45 | 13.79 | 18.65 | 21.92 | 16.95 |
- Zip: `subs/tailor_v10_fam12_g09_s6_agecon_full.zip` (sha1 bc8e4b70336b28d59b0ae0c2409b9514bc357936). Same 24 full
  members, snapshot and tracks as p027.
- Scoring: p027 + `score_override {gender_agree: {w: 0.09}, age_agree: {w: {no_gender: 0.06, gender: 0.075}, conf:
  {s0: 8}}}`: the age cue is multiplied by 1 / (1 + (sv / 8)^2), sv = std of three frozen voice-age estimates
  (audeering 6-layer and 24-layer, each with its training-identity linear map; ridge on training rows). Per pair, no
  test statistics, no language switch (only the track switches the age weight). Chosen on holdout CV
  (`tailor_v10/agecon.py`, CV 15.12 vs 15.22), checked on the new dev estimator (`tailor_v10/NOTES.md` step 5).
- Real CodaBench gain 0.18 over p027 (estimator predicted 0.25); estimator vs CodaBench -0.17.
- Frozen on CPU as cand_fam12_g09_s6_agecon, renamed after CodaBench (uncommitted tv1.score / tv1.attrs / tv2.system changes for `age_agree.conf` and per-track `w`),
  verified: zip diff 0.0 (members differ by 0.11-0.17: the override). Read-only.
- Eval path: as p027 (passes fgen3, fgen4) + aud24 age (pass vgen) and the ridge voice encoders, already extracted
  for new lists by tv2.evallists.

## p027_fam12_g09_s6 (24 members: p026 configs + MetaCLIP2 configs, 6 seeds each; CodaBench 16.71, superseded by p029; 2026-10-31)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-31) | **12.70** | **13.66** | **18.94** | **21.53** | **16.71** |
| new dev estimator `ground_truth_v0/new` (not CodaBench) | 13.45 | 13.79 | 18.65 | 21.92 | 16.95 |
| old estimator (not CodaBench) | 18.45 | 18.49 | 22.40 | 23.30 | 20.66 |
- Zip: `subs/tailor_v9_fam12_g09_s6_full.zip` (sha1 05805dabca9049de1e61290f52d8afa0c756d69e). Equal mean of 24 member
  runs on both tracks: the 4 p024 configs (`*_e_s2_full`), their PE-Core G twins (`*_g_peg_full`) and their PE-Core L +
  MetaCLIP2 twins (`*_g_pemc_full`, tailor_v7 E6), each with seeds 0-2 (original runs) and seeds 3-5 (`*_s345_full`,
  `tailor_v9/sweeps/v9_seeds.sh`).
- Scoring: as p024-p026 except `gender_agree.w` 0.09 on no_gender lists (was 0.03), stored as the system-level
  `score_override {gender_agree: {w: 0.09}}`; age cue 0.06 on all lists, gender direction removed on gender lists. No
  language switch, no cohort norm, no Tier A. The weight was chosen on holdout CV (`tailor_v9/cues.py`), checked on the
  new dev estimator (`tailor_v9/NOTES.md` steps 5-7).
- Holdout twin `fam12_g09_s6`: CV 15.22 (p026 15.30). Snapshot voxblink2 voice 32326 / face 32569.
- Frozen on CPU at git 287db05 + uncommitted tailor_v9 scripts (tv2 code unchanged), renamed from cand_fam12_g09_s6,
  verified: zip within 1e-6 (members differ by up to 0.06 on no_gender rows: the override). Read-only.
- Eval path: needs the `fgen4` (PE-Core G) and `fgen3` (PE-Core L, MetaCLIP2) face passes for new lists.
- Not archived on E: (gain 0.11 < 1-2 points).

## p026_fam8_peg (8 members: p024 + PE-Core G twins; CodaBench 16.82, BEST, reference for the next phases; 2026-10-30)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-30) | **13.29** | **13.80** | **18.94** | **21.25** | **16.82** |
| estimator (not CodaBench) | 19.05 | 18.49 | 22.00 | 22.89 | 20.61 |
- Zip: `subs/tailor_v8_fam8_peg_full.zip` (sha1 cfb11cbdd7d320d15dced998182e2a633a2300a1). Equal mean of 8 members on both
  tracks: p024's 4 members (`*_e_s2_full`, as in p025) and the same 4 configs with `pe_core_g14` (PE-Core G/14 at
  336 px, pass `fgen4`, `tailor_v0/tailor/general4.py`) added to the face set (`*_g_peg_full`, `tailor_v8/sweeps/v8_peg.sh`).
  Same scoring as p024/p025. Holdout twin `fam8_peg` CV 15.30 (p025 15.44). One of 4 pre-chosen mixes (tailor_v8 NOTES
  E2), both better than p025 by less than the 0.35 estimator rule; CodaBench -0.13 vs p025 (ng_en -0.40, ng_bn +0.43,
  g_en 0, g_bn -0.55).
- Not archived on E: (gain 0.13 < 1-2 points).
- Member runs are reached through symlinks in `tailor_v7/x8/runs` (`TV_ROOT=tailor_v7/x8` for tv2.family / freeze).
- Frozen on CPU at git 123e73c (that commit was then amended only to add these notes; code identical) and verified:
  zip within 1e-6. Read-only.
- Eval path: `tv2/evallists.py` runs the `fgen4` pass (PE-Core G, ~18 faces/s on the RTX 4070) for new lists. Dev dry run
  (`lists_devdry`, features from the raw files): max |score diff| vs the zip 7.6e-4 (extraction jitter), estimator cells
  identical (20.61).
- Reference for the next phases (USER 2026-10-30): beat p026 = holdout CV 15.30, full estimator 20.61, CodaBench 16.82.

## p025_fam8_pe_mix (8 members: p024 + PE-Core twins; CodaBench 16.95; 2026-10-27)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-27) | **13.69** | **13.37** | **18.94** | **21.80** | **16.95** |
| estimator (not CodaBench) | 19.44 | 17.92 | 22.81 | 23.02 | 20.80 |
- Zip: `subs/tailor_v7_fam8_pe_mix_full.zip` (sha1 664de67f8b7e7276235183f67ec651d2e038fd57). Equal mean of 8 members on both
  tracks: p024's 4 members (their exact retrained twins `*_e_s2_full` from `tailor_v6/sweeps/f_e.sh`; the e_s2 family zip
  equals the p024 zip, max diff 0) and the same 4 configs with `pe_core_l14` added to the face set (`*_g_pe_full`,
  `tailor_v7/sweeps/f_g.sh`). Same scoring as p024 (gender cue on no_gender, gender direction removed on gender lists,
  age cue on every list). Holdout twin `fam8_mix` CV 15.44 (p024 15.64). One pre-chosen candidate (tailor_v7 NOTES
  E6 step 2b); under the 0.35 estimator rule, so a tie that the user chose to send to CodaBench; CodaBench -0.30 vs p024.
- Not archived on E: (gain 0.30 < 1-2 points).
- Member runs are reached through symlinks in `tailor_v7/x8/runs` (`TV_ROOT=tailor_v7/x8` for tv2.family / freeze).
- Frozen on CPU and verified: members within 1.7e-7, zip within 1e-6; `idsets/` added (sa, savb lists of the configs).
- Eval path: `tv2/evallists.py` now runs the `fgen3` pass (PE-Core) for new lists. Dev dry run (`lists_devdry`, features
  from the raw files): max |score diff| vs the zip 7.8e-4 (extraction jitter), estimator cells identical (20.80).

## p024_fam6_d1_siglip_full_ageall (compliant p023; CodaBench 17.25, best compliant; 2026-10-25)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-27) | **13.69** | **14.08** | **19.14** | **22.07** | **17.25** |
| estimator (not CodaBench) | 19.44 | 17.92 | 23.22 | 23.43 | 21.00 |
- Zip: `subs/tailor_v5_fam6_d1_siglip_full_ageall.zip` (sha1 280461ad97499019dbe961be47f6aa08b0ba515a). The p023 models,
  seeds and statistics, rescored with the age cue on ALL lists (`tv2.rescore <run>_d1_full <run>_d1_full_ageall --set
  score.age_agree.langs=null`; each rescored run dir has a `models` symlink to the p023 member run). Holdout twin
  `fam6_d1_ageall` CV 15.64 (local CV never used the language switch, so it equals p023's).
- The other candidate, no age cue at all (`fam6_d1_full_noage`), is worse on both: CV 16.39, estimator 21.13.
- Same scoring as p021 (gender cue on no_gender lists, gender direction removed on gender lists, age cue everywhere).
  Expected CodaBench was about 17.7; real 17.25. Dropping the switch cost only +0.11 vs p023 (only g_bn moved, 21.66 -> 22.07).
- Frozen and verified: members within 5e-8, zip within 1e-6.
- Archived on E: 2026-10-27 by USER REQUEST: `E:\FLAG27_archive\systems\p024_fam6_d1_siglip_full_ageall.zip`, AES-256,
  7-Zip test OK, extracted copy identical to the staged files (33), sha256
  1fdd54e74bb114d30b0ccb3b0c03264cac33ade9b3a87f0989dbf702b6116d2c (temp and E: copies match). Besides the frozen system it
  holds `idsets/` (sa, savb lists from each member's config; the local frozen copy lacks them, same files as p023's idsets),
  `submission/` (the uploaded zip) and `ARCHIVE_NOTE.txt`.

## p023_fam6_d1_siglip_full (CodaBench 17.14, switch, superseded by p024; 2026-10-13)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-13) | **13.69** | **14.08** | **19.14** | **21.66** | **17.14** |
| estimator (not CodaBench) | 19.44 | 16.50 | 23.22 | 22.34 | 20.38 |
- Zip: `subs/tailor_v5_fam6_d1_siglip_full.zip` (ledger p023). Made by `tailor_v5/sweeps/chain_d.sh` -> `f_d.sh d1` with
  the tailor_v5 D winner `model.loss=siglip` (`TV_ROOT=tailor_v5`); holdout twin `fam6_d1` CV 15.64 (p022 15.98).
- p022 recipe (same data, snapshot s2, encoders incl. vb2_samr100ft; the English-only age cue is set in every member's
  own score config, so no system-level override) with the pairwise sigmoid loss (SigLIP; learned scale init 10, bias
  init -10) instead of SupCon. Retrain: `bash tailor_v5/sweeps/f_d.sh d1 <file with the line model.loss=siglip>`.
- Frozen locally with its idsets (verified: members within 5e-8). Not archived on E: (gain 0.28 < 1-2 points).

## p022_fam6_add100ft_full_agecue_en (CodaBench 17.42; 2026-10-13)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-13) | **13.69** | **13.94** | **19.96** | **22.07** | **17.42** |
| estimator (not CodaBench) | 19.44 | 16.93 | 24.03 | 22.21 | 20.65 |
- Zip: `subs/tailor_v5_fam6_add100ft_full_noagebn.zip` (ledger p022). Same members, seeds and statistics as p021; one
  system-level scoring rule in `system.json` `score_override: {age_agree: {langs: [English]}}`: the age-agreement cue
  (+0.06 x age agreement) is applied only on English lists. Language = list metadata (list file name), like the track;
  each pair is still scored on its own. Chosen on the estimator (tailor_v5 NOTES B4/B4b); CodaBench confirmed it.
- Frozen with `python -m tv2.system freeze ... --score-override "{age_agree: {langs: [English]}}"`; verified: English
  rows of every member within 5e-8 of the run dev_sim, zip within 1e-6. Eval lists: `tv2.evallists` passes `lang`.
- Not archived on E: (gain < 1-2 points).

## p021_fam6_add100ft_full (CodaBench 17.69, best so far, a tie with p020; 2026-10-13)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-13) | **13.69** | **14.22** | **19.96** | **22.89** | **17.69** |
| estimator (not CodaBench) | 19.44 | 18.21 | 24.03 | 23.16 | 21.21 |
- Zip: `subs/tailor_v5_fam6_add100ft_full.zip` (ledger p021). Made by `tailor_v5/sweeps/chain_vb2.sh` -> `f_vb2.sh add100ft
  vb2_samr100ft` (`TV_ROOT=tailor_v5`); holdout twin `fam6_add100ft` CV 15.98 / EST 21.66.
- p020 recipe (snapshot s2, `savb = vb2_southasia_s2.txt`) with two changes: MAV-Celeb v3 share 0 (`mavv3: 0` in both
  phases) and a 5th voice encoder `vb2_samr100ft` (WeSpeaker SimAM-ResNet100, VoxBlink2-pretrained, VoxCeleb2
  fine-tuned; `tailor_v0/tailor/voice_vb2.py`, pass `vgen3`). NEW DATA must be extracted with the `vgen3` pass too.
- One VoxBlink2 training row (file-name collision, tailor_v5/NOTES.md B5) has a zero block in that encoder
  (`tv1.data.gather`).
- Frozen locally (verified: members within 5e-8, zip 1e-6). Not archived on E: (gain < 1-2 points).

## p020_fam6_v4_5050_full (CodaBench 17.83, tie with p019; 2026-10-10)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-11) | **14.09** | **14.51** | **19.96** | **22.75** | **17.83** |
| estimator (not CodaBench) | 19.05 | 19.06 | 23.63 | 23.43 | 21.29 |
- Zip: `subs/tailor_v4_fam6_v4_5050_full.zip` (ledger p020). Made unattended by `tailor_v4/auto.py` (`TV_ROOT=tailor_v4`,
  decisions in `tailor_v4/STATUS.md`); holdout twin `fam6_v4_5050` CV 16.55 / EST 21.87.
- p019 recipe with VoxBlink2 snapshot s2 (`--snapshot voxblink2:voice=32326,face=32569`) and
  `savb = idsets/vb2_southasia_s2.txt` (6,190 South Asian VoxBlink2 speakers; copies in the system's `idsets/`).
- Frozen locally (verified: members within 5e-8, zip 1e-6). Archived on E: 2026-10-12 by USER DECISION ("keep it", password
  given): `E:\FLAG27_archive\systems\p020_fam6_v4_5050_full.zip`, AES-256, 7-Zip test OK, extracted copy identical to the
  local system, sha256 582196ba5a37d27e8b1918ce7fc1555b2582e13b70368f74f93d03581945ccc3 (temp and E: copies match).

## p019_fam6_s1sp50_full (CodaBench 17.90, best so far; 2026-10-09)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-09) | **14.09** | **15.22** | **19.14** | **23.16** | **17.90** |
| estimator (not CodaBench) | 19.64 | 19.49 | 23.01 | 23.43 | 21.39 |
- Zip: `subs/tailor_v3_fam6_s1sp50_full.zip` (ledger p019). Family run `tailor_v3/runs/20261009T045218Z_fam6_s1sp50_full`
  (`TV_ROOT=tailor_v3`); holdout twin family `fam6_s1sp50` CV 16.69 / EST 21.75 (p018 twin 16.85 / 22.06).
- p018 (same 4 heads, seeds 0-2, two-phase schedule, scoring) with two data changes:
  1. VoxBlink2 snapshot s1: 16,014 face / 15,971 voice rows (`--snapshot voxblink2:voice=15971,face=16014`), 1,697
     South Asian VoxBlink2 speakers (p018: 608).
  2. South Asian ids in two groups, so the new VoxBlink2 speakers do not dilute the VoxCeleb2 ones:
     `train.id_groups={sa: idsets/vox2dev_southasia.txt, savb: idsets/vb2_southasia_s1.txt}` (copies in the system's
     `idsets/`), shares flag 0.2, mavv1 0.05, mavv3 0.05, vox2dev 0.4, vox2test 0.05, voxblink2 0.05, sa 0.1, savb 0.1;
     from 85% of the steps: flag 0.3, mavv1 0.05, mavv3 0.05, vox2dev 0.05, vox2test 0.025, voxblink2 0.025, sa 0.25,
     savb 0.25.
- Retrain: `tailor_v3/sweeps/s3_family.sh` (the `_full` half). Rescore: `TV_ROOT=tailor_v3 python -m tv2.system verify
  p019_fam6_s1sp50_full --zip subs/tailor_v3_fam6_s1sp50_full.zip` (2026-10-09: members within 4e-8, zip 1e-6).

## p018_fam6_l85_full (estimator 21.71, 2026-10-09; awaiting CodaBench)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| estimator (not CodaBench) | 20.24 | 19.06 | 23.83 | 23.71 | 21.71 |
- Zip: `subs/tailor_v3_fam6_l85_full.zip` (ledger p018). Family run `tailor_v3/runs/20261009T001855Z_fam6_l85_full`
  (tailor_v3 = `TV_ROOT=tailor_v3`); holdout twin family `fam6_l85` CV 16.85 / EST 22.06.
- Exactly p017 (same 4 heads, data snapshot, South Asian ids and shares, seeds 0-2, scoring) plus a two-phase
  sampling schedule: from 85% of the steps on, identities are drawn with shares flag 0.3, mavv1 0.05, mavv3 0.05,
  vox2dev 0.05, vox2test 0.025, voxblink2 0.025, sa 0.5 (`train.late={from: 0.85, shares: {...}}`).
- Retrain: `tailor_v3/sweeps/n3_family.sh` (the `_full` half). Rescore: `TV_ROOT=tailor_v3 python -m tv2.system verify
  p018_fam6_l85_full --zip subs/tailor_v3_fam6_l85_full.zip` (2026-10-09: members within 6e-8, zip 1e-6).

## p017_fam6_sa20_full (CodaBench 18.63, 2026-10-09)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| **CodaBench** (dev, relayed by the user 2026-10-09) | **14.68** | **15.08** | **21.18** | **23.57** | **18.63** |
| estimator (not CodaBench) | 20.24 | 19.06 | 24.85 | 24.80 | 22.24 |
- Zip: `subs/tailor_v2_fam6_sa20_full.zip` (ledger p017). Family run `tailor_v2/runs/20261008T212929Z_fam6_sa20_full`;
  holdout twin family `fam6_sa20` CV 16.95 / EST 22.70.
- Same 4 heads, recipe and scoring as p016, all identities (`holdout: false`), with two training-data changes:
  1. VoxBlink2 snapshot 12,714 face / 12,686 voice rows (3,313 speakers; p016 had 1,314).
  2. South Asian identities as their own batch share 0.2 (`train.id_groups={sa: tailor_data/work/idsets/southasia_all.txt}`,
     shares flag 0.2, mavv1 0.05, mavv3 0.05, vox2dev 0.4, vox2test 0.05, voxblink2 0.05, sa 0.2). The 1,063 ids:
     VoxBlink2 language folders hi ur ta te ml mr gu pa ne si kn sd (608) + VoxCeleb2 dev speakers whose non-English
     clips are mostly South Asian by VoxLingua LID (455; at least 3 such clips and half of the non-English ones).
     Found automatically from language labels, no identity lookup. Copies of the id files: `idsets/` in the system.
- Retrain: `tailor_v2/sweeps/q_sa20_fam.sh` (the `_full` half). Rescore: `python -m tv2.system verify
  p017_fam6_sa20_full --zip subs/tailor_v2_fam6_sa20_full.zip` (2026-10-09: members within 5e-8, zip 1e-6).

## p016_fam6_l12_full (CodaBench 19.90, 2026-10-08)
| | ng_en | ng_bn | g_en | g_bn | overall |
|---|---:|---:|---:|---:|---:|
| CodaBench (ledger p016) | 16.27 | 15.65 | 23.42 | 24.25 | **19.90** |
| estimator (not CodaBench) | 21.23 | 19.91 | 26.17 | 25.61 | 23.23 |

- Zip: `subs/tailor_v2_fam6_l12_full.zip` (commit 49e74d9). Run dir of the family: `tailor_v2/runs/20261008T033124Z_fam6_cvtop4_l12_full`.
- System: mean of 4 heads on both tracks, each head = mean of 3 seeds (0, 1, 2), all trained on ALL identities (`holdout: false`):

| Member | Faces | Voices | Recipe |
|---|---|---|---|
| p2r1_fn_r100_clip_l12_full | facenet, arcface_r100, clip_vitl14 | wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12 | R1m |
| p2r1_fn_r100_fc7_clip_l12_full | facenet, arcface_r100, vggface_fc7, clip_vitl14 | same | R1m |
| p2r1_mlp_l12_full | facenet, vggface_fc7, clip_vitl14 | same | R1m + MLP 1024 |
| p2r1_fn_farl_cliph_l12_full | facenet, farl_b16, clip_vith14 | same | R1m |

  R1m (`configs/r1m.yaml`): linear towers to 256-d, InfoNCE tau 0.05, 4,000 steps x 512 identities, shares FLAG 0.2 /
  MAV v1 0.05 / MAV v3 0.05 / VoxCeleb2 dev 0.5 / VoxCeleb2 test 0.1 / VoxBlink2 0.1, no augmented FLAG copies.
  Scoring (`tv1/score.py`): degender on gender lists, + 0.03 x P(same gender) on no_gender lists, + 0.06 x age
  agreement (MiVOLO face age vs calibrated audeering voice age) on both. No test statistics anywhere.
- Training data snapshot: VoxBlink2 had 8,764 voice / 8,777 face rows at training time (the fetch has grown since).
  Snapshot = the first N rows (rows are appended; verified bit-exact against the old bank cache).

### Rescore (exact)
```
PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src .venv/bin/python -m tv2.system verify p016_fam6_l12_full --zip subs/tailor_v2_fam6_l12_full.zip
```
Result 2026-10-08: member dev similarities within 5e-8 of the stored run outputs, zip within 1e-6 (print precision),
estimator 23.23 again. Needs only the system folder and the dev features (`tailor_data/features/challenge`).

### Retrain (same recipe; GPU training is not bit-exact, the saved models are the reference)
For each member m (configs in `tailor_v2/configs/p4fam/<m>_l12.yaml`):
```
PYTHONPATH=tailor_v1:tailor_v2 .venv/bin/python -m tv2.run tailor_v2/configs/p4fam/<m>_l12.yaml --name <m>_l12_full \
  --set holdout=false "rows_snapshot={voxblink2: {voice: 8764, face: 8777}}"
PYTHONPATH=tailor_v1:tailor_v2 .venv/bin/python -m tv2.family fam6_cvtop4_l12_full --ng <4 members> --g <4 members>
```
(The original runs had no rows_snapshot key: it was not needed then, VoxBlink2 had exactly those rows.)

### Score a new test set (e.g. the eval lists of 11 Nov, or another dataset)
`tv2/evallists.py` (folder of FLAG-style lists: `<track>/<Lang>_test.txt`, lines `<pair_id> <voice> <face>`):
```
PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src .venv/bin/python -m tv2.evallists register eval <folder>   # source lists_eval
... -m tv2.evallists extract eval            # all tailor_v0 passes + finalize (GPU, resumable; about 20 min for dev size)
... -m tv2.evallists score eval p016_fam6_l12_full --out subs/<name>.zip
```
Dry run 2026-10-09 (dev lists registered as `lists_devdry`, extracted from the raw files, scored by the frozen system):
max |score diff| vs `subs/tailor_v2_fam6_l12_full.zip` 4.9e-4 (GPU extraction jitter), estimator cells identical
(21.23 / 19.91 / 26.17 / 25.61). Encoders and checkpoints are pinned in the code and in `docs/declarations.md`.
Every pair is scored on its own from fixed models and training-only statistics (no Tier A or B).
Dry run 2026-10-13 for p021/p022 (the eval extraction had no `vgen3` pass, so these systems could not have scored eval
lists; fixed in `tv2/evallists.py` PASSES/FINALIZE): `lists_devdry` + vgen3, scored by `p022_fam6_add100ft_full_agecue_en`
and `p021_fam6_add100ft_full`: max |score diff| vs the CodaBench zips 8.6e-4 (extraction jitter), p022 estimator cells
identical (19.44 / 16.93 / 24.03 / 22.21 = 20.65). The language rule reaches eval lists through the `lang` column.
