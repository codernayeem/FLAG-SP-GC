# tailor_v3 notes (newest first)

Every probe = 2-head family (head_a + head_b, 3 seeds each), holdout CV v3 + estimator (EST, not CodaBench).
Reference: p017 data on these heads = n1_ref_sa20; p016 data mix = n1_ref_p016mix.

## Night 1, stage 1 (2026-10-09, `sweeps/n1_share.yaml`; seeds 0-2)
| Variant | Change vs p017 data | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| n1_ref_p016mix | no sa group, p016 shares | 18.00 | 23.24 | 20.63 | 19.35 | 26.68 | 26.29 |
| **n1_ref_sa20** | (p017: sa 0.2) | 17.54 | 22.34 | 20.44 | 19.49 | 25.05 | 24.39 |
| n1_sa15 | sa 0.15 | 17.70 | 22.87 | 20.44 | 19.77 | 26.07 | 25.20 |
| n1_sa25 | sa 0.25 | 17.72 | 22.75 | 20.83 | 20.06 | 25.05 | 25.07 |
| n1_sa20_from_v2d | sa taken from vox2dev only | 17.99 | 22.70 | 20.63 | 19.77 | 25.46 | 24.93 |
| n1_sa20_flag10 | flag 0.1 | 17.51 | 23.07 | 21.03 | 19.77 | 26.27 | 25.20 |
| n1_sa20_flag30 | flag 0.3 | 17.53 | 22.71 | 20.83 | 19.63 | 25.87 | 24.52 |
| n1_sa20_rows | within: rows | 17.85 | 23.05 | 22.02 | 19.63 | 25.46 | 25.07 |
| n1_sa20_s6000 | 6,000 steps | 17.67 | 22.53 | 20.44 | 19.49 | 25.25 | 24.93 |
| n1_late75_sa40 | sa 0.06, last 25% sa 0.4 / flag 0.3 | 17.46 | 22.54 | 21.03 | 19.49 | 24.44 | 25.20 |
| n1_late50_sa40 | same from 50% | 17.51 | 22.68 | 21.43 | 19.63 | 24.85 | 24.80 |
| n1_sa20_late75_sa40 | sa 0.2, last 25% sa 0.4 / flag 0.3 | **17.36** | 22.48 | 21.03 | 19.91 | 23.63 | 25.34 |
| **n1_sa20_late90_sa50** | sa 0.2, last 10% sa 0.5 / flag 0.3 | 17.61 | **21.89** | 20.63 | 19.20 | 23.63 | 24.11 |
- The probe reproduces the family effect of the sa share (-0.46 CV, -0.90 EST vs p016 mix).
- Share size 0.2 and FLAG 0.2 are local optima; per-clip sampling, longer training, sa from vox2dev only all lose.
- Two-phase schedules (region-heavy end of training) help CV (late75) or EST (late90); single 3-seed runs, so stage
  2 re-runs them with 5 new seeds (10-14).

## Night 1, stage 2 (`sweeps/n2_late.yaml`; 5 NEW seeds 10-14; base = p017 data, sa 0.2)
| Variant | late phase | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| n2_ref_sa20 | none | 17.71 | 22.65 | 20.44 | 19.49 | 25.87 | 24.80 |
| n2_late95_sa50 | last 5%: sa 0.5 flag 0.3 | 17.72 | 22.58 | 20.44 | 19.49 | 25.87 | 24.52 |
| n2_late90_sa50 | last 10%: sa 0.5 flag 0.3 | 17.78 | 22.29 | 20.63 | 19.49 | 24.24 | 24.80 |
| n2_late90_sa40_flag40 | last 10%: sa 0.4 flag 0.4 | 17.75 | 22.28 | 20.44 | 19.63 | 24.24 | 24.80 |
| n2_late90_sa60 | last 10%: sa 0.6 flag 0.25 | 17.76 | 22.16 | 20.44 | 19.49 | 24.03 | 24.66 |
| **n2_late85_sa50** | last 15%: sa 0.5 flag 0.3 | 17.71 | **22.12** | 20.63 | 19.77 | 23.42 | 24.66 |
| n2_late75_sa40 | last 25%: sa 0.4 flag 0.3 | **17.51** | 22.36 | 21.03 | 19.77 | 23.83 | 24.80 |
- Seed noise (ref, seeds 0-2 vs 10-14): CV 17.54 vs 17.71, EST 22.34 vs 22.65.
- A region-heavy end phase lowers EST by 0.3-0.5 in both seed sets, mostly gender/English (25.9 -> 23.4-24.2), with
  CV unchanged (late 10-15%) or better (late 25%). Chosen for stage 3: last 15% (sa 0.5, flag 0.3), the middle of
  the good range rather than the single best cell.

## Night 1, stage 3: full family with the end phase (`sweeps/n3_family.sh`; last 15%: sa 0.5, flag 0.3) -> p018
| Member | holdout CV | holdout EST | (p017 recipe) | full EST | (p017 recipe) |
|---|---:|---:|---:|---:|---:|
| fn + r100 + CLIP-L | 17.71 | 22.41 | 17.58 / 22.83 | 22.32 | 22.57 |
| fn + r100 + fc7 + CLIP-L | 17.97 | 22.13 | 17.93 / 22.63 | 22.06 | 22.43 |
| MLP (fn + fc7 + CLIP-L) | 18.07 | 22.84 | 18.36 / 25.07 | 22.67 | 24.09 |
| fn + FaRL + CLIP-H | 17.92 | 23.32 | 18.07 / 23.63 | 23.08 | 23.23 |
| **family fam6_l85 / fam6_l85_full** | **16.85** | **22.06** | 16.95 / 22.70 | **21.71** | 22.24 |
- Family full: ng_en 20.24, ng_bn 19.06, g_en 23.83, g_bn 23.71 (p017: 20.24, 19.06, 24.85, 24.80). Wins on CV and
  EST, no cell worse. The MLP head gains most (-1.4 to -2.2 EST). Frozen as p018_fam6_l85_full.

## Night 1, stage 4: head hyperparameters under the p018 recipe (`sweeps/n4_head.yaml`; seeds 0-2)
| Variant | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| n4_ref_l85 (tau 0.05, dim 256, p_in 0.7, lr 1e-3, batch 512, wd 1e-4) | 17.63 | 22.07 | 20.63 | 19.63 | 23.22 | 24.80 |
| n4_tau04 | **17.33** | 21.87 | 19.84 | 19.63 | 23.22 | 24.80 |
| n4_tau07 | 18.16 | 22.59 | 21.43 | 19.49 | 24.64 | 24.80 |
| n4_dim384 | 17.62 | 22.38 | 20.83 | 19.91 | 23.83 | 24.93 |
| n4_dim128 | 17.51 | 21.94 | 20.44 | 19.77 | 23.01 | 24.52 |
| n4_pin06 | 17.40 | 22.36 | 20.63 | 19.77 | 23.83 | 25.20 |
| n4_pin08 | 17.81 | 22.46 | 21.23 | 19.35 | 24.85 | 24.39 |
| n4_lr2e3 | 17.59 | 22.15 | 20.63 | 19.63 | 23.42 | 24.93 |
| n4_lr5e4 | 17.66 | 21.89 | 20.83 | 19.35 | 23.01 | 24.39 |
| n4_b1024 | 17.78 | 22.71 | 21.03 | 19.63 | 24.44 | 25.75 |
| n4_b256 | 17.87 | **21.53** | 19.64 | 19.77 | 23.01 | 23.71 |
| n4_wd1e3 | 17.63 | 22.07 | 20.63 | 19.63 | 23.22 | 24.80 |
- Candidates (stage 5 re-runs them with seeds 10-14): tau 0.04 (wins both), dim 128 (small win both), lr 5e-4 (EST),
  batch 256 (EST -0.54 but CV +0.24).

## Night 1, stage 5: confirmation with 5 NEW seeds 10-14 (`sweeps/n5_confirm.yaml`, p018 recipe)
| Variant | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| n5_ref_l85 | 17.71 | 22.12 | 20.63 | 19.77 | 23.42 | 24.66 |
| n5_tau04 | 17.43 | 21.86 | 19.84 | 19.77 | 23.01 | 24.80 |
| n5_tau03 | **17.12** | 22.03 | 20.04 | 20.20 | 22.40 | 25.48 |
| n5_dim128 | 17.63 | 21.90 | 20.44 | 19.49 | 23.42 | 24.25 |
| **n5_tau04_dim128** | 17.24 | **21.71** | 19.84 | 19.49 | 23.01 | 24.52 |
| n5_lr5e4 | 17.75 | 21.89 | 20.34 | 19.49 | 23.63 | 24.11 |
| n5_tau04_lr5e4 | 17.33 | 21.96 | 20.04 | 19.77 | 23.22 | 24.80 |
| n5_b256 | 17.81 | 21.84 | 20.04 | 19.63 | 23.83 | 23.84 |
- Confirmed in both seed sets: tau 0.04 (CV -0.30/-0.28, EST -0.20/-0.26) and dim 128 (-0.12/-0.08, -0.13/-0.22);
  together tau 0.04 + dim 128: CV -0.47, EST -0.41 (seeds 10-14) -> stage 6 full family. tau 0.03: best CV but EST
  flat and Bangla cells worse. lr 5e-4 and batch 256: EST only (CV flat or worse) -> not taken.

## Night 1, stage 6: full family with tau 0.04 + dim 128 (`sweeps/n6_family.sh`)
| Member (holdout CV / EST, full EST) | t4d128 | p018 (l85) |
|---|---|---|
| fn + r100 + CLIP-L | 17.06 / 22.32, 22.06 | 17.71 / 22.41, 22.32 |
| fn + r100 + fc7 + CLIP-L | 17.67 / 21.98, **21.56** | 17.97 / 22.13, 22.06 |
| MLP | 18.24 / 23.15, 22.34 | 18.07 / 22.84, 22.67 |
| fn + FaRL + CLIP-H | 17.73 / 23.30, 22.89 | 17.92 / 23.32, 23.08 |
| family holdout (CV / EST) | **16.71** / 22.16 | 16.85 / 22.06 |
| family full EST | 21.66 (20.04, 18.78, 23.42, 24.39) | 21.71 (20.24, 19.06, 23.83, 23.71) |
| mixed (MLP from l85, chosen by member CV) holdout | 16.73 / 22.08 | |
| union of both families (8 heads) | holdout 16.73 / 21.94, full 21.69 | |
- Members gain (CV -0.2 to -0.65, full EST -0.15 to -0.5) but the families tie p018 (EST 21.66 vs 21.71): the
  ensemble already averages out what tau/dim fix in single heads. No p019; p018 stays the candidate.

## Night 1, stage 7: scoring cues on p018 members (`sweeps/n7_cues.sh`, `n7b_ga.sh`; rescoring, no retraining)
Default: degender on gender lists, gender_agree 0.03 (no_gender), age_agree 0.06. Holdout family 16.85 / 22.06.
| Cue change | fam CV | fam EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| age 0.03 | 17.00 | 21.87 | 21.03 | 17.64 | 25.25 | 23.57 |
| age 0.09 | 17.13 | 22.51 | 21.23 | 20.06 | 23.42 | 25.34 |
| age 0 | 17.63 | 22.45 | 21.63 | **17.50** | 26.68 | 23.98 |
| gender_agree 0 | 17.00 | 22.25 | 22.02 | 18.92 | 23.83 | 24.25 |
| gender_agree 0.06 | 16.85 | 21.92 | 20.83 | 18.78 | 23.83 | 24.25 |
| gender_agree 0.09 | 16.85 | 21.86 | 20.73 | 18.63 | 23.83 | 24.25 |
| no degender | 16.89 | 23.02 | 21.23 | 18.92 | 25.25 | 26.70 |
| full family, gender_agree 0.06 | | 21.66 | 20.04 | 19.06 | 23.83 | 23.71 |
- Defaults stay (age 0.06 is the CV optimum; degender essential). gender_agree 0.06-0.09: EST -0.05 on the full
  family, not worth a new system.
- Finding: the age cue helps English lists a lot (g_en 26.68 -> 23.83) but HURTS Bangla no_gender (17.50 without,
  18.92 with): the audeering voice age is probably unreliable on Bangla speech (unseen language). A per-language
  weight would use list metadata (allowed, like the track) but could only be tuned on the dev estimator (local CV has
  no Bangla lists): overfitting risk on 30 dev identities. Not done; candidate for a user decision.

## Night 1, stage 8: new encoder sets as single heads (`sweeps/n8_diverse.yaml`; p018 recipe, holdout, seeds 0-2)
Reference head_a (fn + r100 + CLIP-L; r293 + ECAPA-SB + r34 + aud24_l12): 17.71 / 22.41.
| Head | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| faces fn + r100 + SigLIP2 | 17.63 | 24.16 | 21.63 | 22.05 | 24.64 | 28.34 |
| faces fn + r100 + CLIP-H | 17.52 | 23.08 | 21.03 | 20.91 | 24.64 | 25.75 |
| faces fn + AdaFace + CLIP-L | 17.63 | **22.20** | 20.44 | 20.06 | 24.03 | 24.25 |
| faces fn + fc7 + CLIP-L (linear) | 18.16 | 23.29 | 21.63 | 19.35 | 26.27 | 25.89 |
| faces fn + r100 + CLIP-L + CLIP-H | **17.04** | 22.27 | 20.44 | 20.06 | 23.22 | 25.34 |
| voices + WavLM-SV | 17.24 | 22.34 | 20.44 | 19.91 | 24.64 | 24.39 |
| voices ECAPA-org instead of ECAPA-SB | 17.66 | 22.55 | 21.03 | 20.06 | 24.44 | 24.66 |
Extended holdout families (p018's 4 members + new heads, equal weights):
| Family | CV | EST |
|---|---:|---:|
| p018 members (fam6_l85) | 16.85 | 22.06 |
| + CLIP-L/H head | 16.75 | 22.16 |
| + CLIP-L/H + AdaFace | 16.82 | 21.89 |
| + CLIP-L/H + AdaFace + WavLM | 16.85 | 22.03 |
| + WavLM head | 16.90 | 21.98 |
- Better single heads do not move the family: the ensemble has saturated at about 16.8 CV / 22.0 EST (holdout),
  21.7 EST (full). SigLIP2 fails on Bangla. Night 1 conclusion: p018 stays; model-side levers (share design aside)
  are exhausted on this data. Remaining levers: more South Asian identities (new VoxBlink2 snapshot) and the
  per-language age cue (user decision).

## Stage 3: VoxBlink2 snapshot s1 (2026-10-09, user go; `sweeps/s1_snapshot.yaml`, `s2_confirm.yaml`)
Snapshot s1 = rows finalized 09:45: voice 15,971 / face 16,014 (p018: 12,686 / 12,714); 1,697 South Asian VoxBlink2
speakers with both modalities (p018: 608; about 2.9 clips each). Sampling is uniform over identities inside a group,
so merging them into `sa` would cut the VoxCeleb2 part (455 ids, the ones that carried the gain) from 43% to 21%;
the split variants use two groups: `sa` = `vox2dev_southasia.txt`, `savb` = `vb2_southasia_s1.txt`.
Probe family (head_a + head_b), p018 recipe (late 0.85):
| Variant | seeds | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| reference n4_ref_l85 (old snapshot) | 0-2 | 17.63 | 22.07 | 20.63 | 19.63 | 23.22 | 24.80 |
| s1_old (new rows, old sa list) | 0-2 | 17.45 | 22.17 | 20.83 | 19.49 | 23.83 | 24.52 |
| s1_all (one merged sa group, 2,152 ids) | 0-2 | 17.71 | 22.40 | 20.24 | 20.20 | 23.83 | 25.34 |
| s1_split (sa/savb 43/57, as p018) | 0-2 | 17.26 | 21.93 | 20.63 | 19.20 | 24.03 | 23.84 |
| s1_split50 (50/50) | 0-2 | 17.25 | 21.95 | 20.83 | 19.49 | 23.63 | 23.84 |
| reference n5_ref_l85 (old snapshot) | 10-14 | 17.71 | 22.12 | 20.63 | 19.77 | 23.42 | 24.66 |
| s2_split | 10-14 | 17.32 | 21.98 | 20.44 | 19.49 | 24.03 | 23.98 |
| s2_split50 | 10-14 | 17.36 | **21.83** | 20.44 | 19.49 | 23.83 | 23.57 |
| s2_split_sa30 (phase-1 South Asian share 0.3) | 10-14 | 17.39 | 21.98 | 20.63 | 19.91 | 23.01 | 24.39 |
| reference n5_tau04_dim128 (old snapshot) | 10-14 | 17.24 | 21.71 | 19.84 | 19.49 | 23.01 | 24.52 |
| s2_split_t4d128 | 10-14 | 17.18 | 21.75 | 20.44 | 19.77 | 22.40 | 24.39 |
- More South Asian VoxBlink2 speakers help only when kept apart from the VoxCeleb2 South Asian ids: split groups give
  CV -0.35 to -0.4 in both seed sets, EST -0.15 to -0.3; the merged group is worse. Gain mostly on g_bn.
- Does not stack with tau 0.04 + dim 128 (tie). Full family: `sweeps/s3_family.sh` (split50, p018 settings).

Full family (`sweeps/s3_family.sh`, split50, p018 settings, 4 heads, seeds 0-2):
| Family | CV (holdout) | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| p018 fam6_l85 / _full | 16.85 | 21.71 | 20.24 | 19.06 | 23.83 | 23.71 |
| fam6_s1sp50 / _full | **16.69** | **21.39** | 19.64 | 19.49 | 23.01 | 23.43 |
- Wins both: frozen as p019_fam6_s1sp50_full (`tailor_v2/SYSTEMS.md`), zip `subs/tailor_v3_fam6_s1sp50_full.zip`.
  ng_bn is 0.4 worse than p018 (within noise), the other three cells better.

## CodaBench (relayed by the user 2026-10-09)
| System | CodaBench | ng_en | ng_bn | g_en | g_bn | EST |
|---|---:|---:|---:|---:|---:|---:|
| p017 | 18.63 | 14.68 | 15.08 | 21.18 | 23.57 | 22.24 |
| p019 | **17.90** | 14.09 | 15.22 | 19.14 | 23.16 | 21.39 |
- Estimator -3.5 to -3.6 vs CodaBench, ranking correct. tailor_v3 closed: `README.md`; next `tailor_v4/PLAN.md`.
