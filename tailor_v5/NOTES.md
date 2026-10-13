# tailor_v5 notes (CV = holdout CV, EST = estimator, not CodaBench)

## B2 cross-modal cohort AS-norm (2026-10-11): negative
Rescore of `ref__a` (probe head a, p020 recipe). Cohort = prototypes of training identities of the other modality.

| Scoring | CV | EST | ng_en | ng_bn | g_en | g_bn | Vox unheard g / ng |
|---|---:|---:|---:|---:|---:|---:|---:|
| ref__a (cosine + cues) | **17.03** | **21.85** | 19.84 | 19.49 | 23.83 | 24.25 | 12.3 / 8.1 |
| AS-norm, all identities, k 200 | 18.97 | 23.81 | 23.41 | 18.92 | 28.11 | 24.80 | 9.8 / 6.5 |
| AS-norm, South Asian identities | 19.78 | 22.85 | 22.02 | 19.20 | 24.85 | 25.34 | 17.1 / 13.8 |
| AS-norm all, scale 0.03 (cues keep their weight) | 17.88 | 23.39 | 21.03 | 20.06 | 26.88 | 25.61 | 10.6 / 7.2 |
| AS-norm all, scale 0.08 | 18.51 | 23.49 | 22.42 | 18.92 | 27.70 | 24.93 | 9.9 / 6.4 |

Only the VoxCeleb2 unheard cells gain (their own domain is in the cohort); FLAG, MAV and the estimator lose.
A region-matched cohort is worse still. Not used.

## A. Data attribution, probe family (2 heads x seeds 0-2), snapshot s2 (2026-10-12)
Differences vs `ref` (p020 recipe) in brackets; noise about 0.3.

### Leave one group out
| run | CV | FLAG ng | FLAG g | MAV unh ng | Vox unh ng | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ref | 16.93 | 12.44 | 19.08 | 15.00 | 8.40 | 21.74 | 20.04 | 19.20 | 23.63 | 24.11 |
| loo_flag | 17.54 (+0.61) | 12.56 (+0.12) | 20.62 (+1.54) | 15.30 (+0.30) | 7.60 (-0.80) | 23.45 (+1.71) | 21.03 (+0.99) | 20.48 (+1.28) | 25.87 (+2.24) | 26.43 (+2.32) |
| loo_mavv1 | 17.14 (+0.21) | 12.20 (-0.24) | 19.19 (+0.11) | 15.05 (+0.05) | 7.70 (-0.70) | 22.04 (+0.30) | 19.25 (-0.79) | 20.06 (+0.86) | 24.44 (+0.81) | 24.39 (+0.28) |
| loo_mavv3 | 16.93 (+0.00) | 12.32 (-0.12) | 19.31 (+0.23) | 14.80 (-0.20) | 8.30 (-0.10) | 21.02 (-0.72) | 19.25 (-0.79) | 18.92 (-0.28) | 23.01 (-0.62) | 22.89 (-1.22) |
| loo_vox2dev | 18.01 (+1.08) | 14.81 (+2.37) | 22.63 (+3.55) | 14.30 (-0.70) | 12.05 (+3.65) | 22.31 (+0.57) | 20.63 (+0.59) | 19.91 (+0.71) | 24.03 (+0.40) | 24.66 (+0.55) |
| loo_vox2test | 16.87 (-0.06) | 12.44 (+0.00) | 19.19 (+0.11) | 14.90 (-0.10) | 8.15 (-0.25) | 21.20 (-0.54) | 19.44 (-0.60) | 19.63 (+0.43) | 22.00 (-1.63) | 23.71 (-0.40) |
| loo_voxblink2 | 17.04 (+0.11) | 12.56 (+0.12) | 19.79 (+0.71) | 14.75 (-0.25) | 8.25 (-0.15) | 21.46 (-0.28) | 19.44 (-0.60) | 19.63 (+0.43) | 23.22 (-0.41) | 23.57 (-0.54) |
| loo_sa | 17.43 (+0.50) | 11.73 (-0.71) | 18.96 (-0.12) | 16.10 (+1.10) | 9.15 (+0.75) | 22.29 (+0.55) | 19.64 (-0.40) | 20.20 (+1.00) | 23.83 (+0.20) | 25.48 (+1.37) |
| loo_savb | 17.07 (+0.14) | 11.97 (-0.47) | 18.72 (-0.36) | 15.80 (+0.80) | 9.05 (+0.65) | 22.18 (+0.44) | 20.63 (+0.59) | 19.20 (+0.00) | 24.24 (+0.61) | 24.66 (+0.55) |

### South Asian VoxBlink2 scaling (savb size; loo_savb = 0, ref = 6,190)
| run | CV | FLAG ng | FLAG g | MAV unh ng | Vox unh ng | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loo_savb | 17.07 (+0.14) | 11.97 (-0.47) | 18.72 (-0.36) | 15.80 (+0.80) | 9.05 (+0.65) | 22.18 (+0.44) | 20.63 (+0.59) | 19.20 (+0.00) | 24.24 (+0.61) | 24.66 (+0.55) |
| n750 | 17.58 (+0.65) | 12.91 (+0.47) | 20.02 (+0.94) | 15.50 (+0.50) | 8.80 (+0.40) | 22.45 (+0.71) | 20.83 (+0.79) | 20.06 (+0.86) | 24.24 (+0.61) | 24.66 (+0.55) |
| n1500 | 17.11 (+0.18) | 12.56 (+0.12) | 19.08 (+0.00) | 15.25 (+0.25) | 8.45 (+0.05) | 22.05 (+0.31) | 20.83 (+0.79) | 19.20 (+0.00) | 24.44 (+0.81) | 23.71 (-0.40) |
| n3000 | 17.08 (+0.15) | 12.80 (+0.36) | 19.43 (+0.35) | 14.90 (-0.10) | 8.35 (-0.05) | 21.63 (-0.11) | 19.84 (-0.20) | 19.49 (+0.29) | 23.63 (+0.00) | 23.57 (-0.54) |
| ref | 16.93 | 12.44 | 19.08 | 15.00 | 8.40 | 21.74 | 20.04 | 19.20 | 23.63 | 24.11 |

### Region at equal size: one target group of 455 ids (share 0.2, late 0.5), all other South Asian ids excluded
| run | CV | FLAG ng | FLAG g | MAV unh ng | Vox unh ng | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reg_nosa | 18.18 | 12.68 | 18.60 | 17.40 | 9.10 | 23.41 | 20.83 | 19.91 | 27.29 | 25.61 |
| reg_sa_vox2 | 17.07 (-1.11) | 12.44 (-0.24) | 19.55 (+0.95) | 15.35 (-2.05) | 10.25 (+1.15) | 22.39 (-1.02) | 20.83 (+0.00) | 19.91 (+0.00) | 24.03 (-3.26) | 24.80 (-0.81) |
| reg_vox2_nonsa | 18.59 (+0.41) | 12.68 (+0.00) | 18.72 (+0.12) | 18.25 (+0.85) | 9.15 (+0.05) | 23.70 (+0.29) | 21.03 (+0.20) | 20.20 (+0.29) | 27.29 (+0.00) | 26.29 (+0.68) |
| reg_vb2_hi | 19.09 (+0.91) | 13.15 (+0.47) | 20.02 (+1.42) | 18.40 (+1.00) | 10.80 (+1.70) | 23.75 (+0.34) | 21.23 (+0.40) | 21.05 (+1.14) | 26.68 (-0.61) | 26.02 (+0.41) |
| reg_vb2_ur | 20.37 (+2.19) | 14.57 (+1.89) | 20.97 (+2.37) | 20.35 (+2.95) | 11.50 (+2.40) | 24.69 (+1.28) | 22.82 (+1.99) | 22.48 (+2.57) | 26.48 (-0.81) | 26.98 (+1.37) |
| reg_vb2_drav | 19.33 (+1.15) | 14.57 (+1.89) | 20.85 (+2.25) | 17.80 (+0.40) | 10.40 (+1.30) | 23.52 (+0.11) | 20.44 (-0.39) | 20.34 (+0.43) | 26.48 (-0.81) | 26.84 (+1.23) |
| reg_vb2_saoth | 18.87 (+0.69) | 12.56 (-0.12) | 19.91 (+1.31) | 18.30 (+0.90) | 10.15 (+1.05) | 23.90 (+0.49) | 21.23 (+0.40) | 20.63 (+0.72) | 26.07 (-1.22) | 27.66 (+2.05) |
| reg_vb2_nonsa | 19.17 (+0.99) | 14.10 (+1.42) | 21.33 (+2.73) | 17.50 (+0.10) | 9.10 (+0.00) | 23.99 (+0.58) | 21.63 (+0.80) | 19.91 (+0.00) | 26.48 (-0.81) | 27.93 (+2.32) |

### Confirm with seeds 10-14 (a_data2)
| run | CV | FLAG ng | FLAG g | MAV unh ng | Vox unh ng | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c_ref | 17.08 | 12.44 | 19.43 | 15.15 | 8.30 | 21.67 | 19.84 | 19.49 | 23.63 | 23.71 |
| c_loo_mavv3 | 16.84 (-0.24) | 12.20 (-0.24) | 19.19 (-0.24) | 14.85 (-0.30) | 8.45 (+0.15) | 21.08 (-0.59) | 19.25 (-0.59) | 18.63 (-0.86) | 23.01 (-0.62) | 23.43 (-0.28) |
| c_loo_vox2test | 17.01 (-0.07) | 12.44 (+0.00) | 19.43 (+0.00) | 15.00 (-0.15) | 8.55 (+0.25) | 21.48 (-0.19) | 19.25 (-0.59) | 19.63 (+0.14) | 23.22 (-0.41) | 23.84 (+0.13) |
| c_loo_mavv3_vox2test | 16.85 (-0.23) | 12.68 (+0.24) | 19.31 (-0.12) | 14.60 (-0.55) | 8.55 (+0.25) | 21.12 (-0.55) | 19.84 (+0.00) | 18.92 (-0.57) | 22.40 (-1.23) | 23.30 (-0.41) |

(seeds 0-2: loo_mavv3_vox2test CV 16.80 EST 21.04)

Findings:
- FLAG train (70 ids, in domain) is the most valuable source for the estimator (+1.7 without it, gender lists +2.2/+2.3).
- VoxCeleb2 dev carries the local CV (+1.1) and the FLAG CV cells; the 455 South Asian VoxCeleb2 ids alone are worth
  CV -1.1 / EST -1.0 at equal size (reg_sa_vox2 vs reg_nosa).
- Region matters WITHIN VoxCeleb2 (South Asian vs random non-South-Asian, 455 each: CV 17.07 vs 18.59, EST 22.39 vs
  23.70) but NOT within VoxBlink2 (Hindi 19.09 / 23.75 vs non-South-Asian 19.17 / 23.99), and a heavy VoxBlink2 target
  group is worse than none (CV +0.7 to +2.2): VoxBlink2 identities (1 face frame per clip from 480p video, 2-3 clips
  per speaker) are weaker training data than VoxCeleb2 ones. The South Asian VoxBlink2 group helps only as a small
  second group next to the VoxCeleb2 one (loo_savb +0.44 EST); its scaling flattens after about 3,000 speakers.
- MAV-Celeb v3 (English-German) hurts the FLAG lists: dropping it gives EST -0.72 / -0.59 and CV 0.00 / -0.24 on two seed
  sets. VoxCeleb2 test and non-South-Asian VoxBlink2 are near neutral (EST -0.2 to -0.5, not confirmed).
  -> full family without MAV v3: `sweeps/f_nomav3.sh` (p021 candidate).
  Result 2026-10-12 (fam6, snapshot s2): holdout `fam6_nomav3` CV 16.61 / EST 21.77 (ng_en 20.63 ng_bn 19.20 g_en 24.24
  g_bn 23.02); all ids `fam6_nomav3_full` EST 21.37 (ng_en 19.64 ng_bn 18.92 g_en 23.63 g_bn 23.30). p020: CV 16.55,
  EST 21.87 holdout / 21.29 full. A TIE at family level: the probe gain (2 heads) does not survive the 6-head family.
  Not frozen, no zip. Kept as the base recipe for the B5 encoder probes (it is no worse and uses less data).

## B1. Voice NAP (language-shift subspace removal), 2026-10-12: negative, but informative
| run | CV | FLAG ng | FLAG g | MAV unh ng | Vox unh ng | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ref | 16.93 | 12.44 | 19.08 | 15.00 | 8.40 | 21.74 | 20.04 | 19.20 | 23.63 | 24.11 |
| nap_lang2 | 17.29 (+0.36) | 12.68 (+0.24) | 19.31 (+0.23) | 15.30 (+0.30) | 8.25 (-0.15) | 22.47 (+0.73) | 20.24 (+0.20) | 20.06 (+0.86) | 25.87 (+2.24) | 23.71 (-0.40) |
| nap_lang4 | 17.25 (+0.32) | 12.56 (+0.12) | 19.43 (+0.35) | 15.15 (+0.15) | 8.45 (+0.05) | 23.11 (+1.37) | 21.63 (+1.59) | 20.20 (+1.00) | 26.48 (+2.85) | 24.11 (+0.00) |
| nap_lang8 | 17.07 (+0.14) | 12.44 (+0.00) | 18.72 (-0.36) | 15.25 (+0.25) | 8.40 (+0.00) | 23.17 (+1.43) | 21.63 (+1.59) | 19.91 (+0.71) | 27.70 (+4.07) | 23.43 (-0.68) |
| nap_lang16 | 17.36 (+0.43) | 11.85 (-0.59) | 19.43 (+0.35) | 16.05 (+1.05) | 8.45 (+0.05) | 23.32 (+1.58) | 22.42 (+2.38) | 19.20 (+0.00) | 27.70 (+4.07) | 23.98 (-0.13) |
| nap_session4 | 17.35 (+0.42) | 12.56 (+0.12) | 19.08 (+0.00) | 15.50 (+0.50) | 8.05 (-0.35) | 22.66 (+0.92) | 20.83 (+0.79) | 20.20 (+1.00) | 24.95 (+1.32) | 24.66 (+0.55) |
| nap_session8 | 17.21 (+0.28) | 12.68 (+0.24) | 19.43 (+0.35) | 15.10 (+0.10) | 8.05 (-0.35) | 22.63 (+0.89) | 20.63 (+0.59) | 19.63 (+0.43) | 25.87 (+2.24) | 24.39 (+0.28) |
| nap_random8 | 17.13 (+0.20) | 12.56 (+0.12) | 19.55 (+0.47) | 15.25 (+0.25) | 8.35 (-0.05) | 21.36 (-0.38) | 19.84 (-0.20) | 19.35 (+0.15) | 23.22 (-0.41) | 23.02 (-1.09) |

Removing the within-speaker language-shift directions hurts the estimator (+0.7 to +1.6, worst on the English lists),
more than removing the same number of random directions (nap_random8: -0.38 EST, +0.2 CV) or same-language session
directions (+0.9). So the directions along which one speaker's voice moves between English and another language carry
information that helps face matching (accent / region cues), not only nuisance. Not used; reported as an analysis
result (language information in the voice embedding is useful for face-voice association).

## B5. VoxBlink2-pretrained WeSpeaker encoders (pass vgen3), 2026-10-12: CV gain, estimator tie
Extraction done 22:11 for all 15 voice sources. Transient errors (out of memory with 6 workers, one read error) were
redone with `tailor.extract --retry-errors`; every VoxCeleb2 part now matches wespeaker_r293 row for row. One VoxBlink2
row (`te/id022454/PsoKIvmArZQ_16.36`) lost its audio to a fetcher file-name collision (`with_suffix` cut "_16.36" to
"_16"; 9 of 46,560 clips, fixed in youtube.py for new clips) and gets a zero block in the new encoders only
(`tv1.data.gather`, at most 1 in 10,000 rows of an external source).

Recipe = loo_mavv3 (snapshot s2, no MAV v3), seeds 0-2, 2-head family:
| run | voice encoders | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| loo_mavv3 | r293 ecapa_sb r34 aud24 | 16.93 | 21.02 | 19.25 | 18.92 | 23.01 | 22.89 |
| vb_add100 | + samr100 | 16.40 | 21.15 | 19.44 | 18.92 | 23.22 | 23.02 |
| vb_add100ft | + samr100ft | 16.32 | 21.03 | 19.25 | 18.63 | 23.22 | 23.02 |
| vb_addboth | + both | 16.01 | 21.23 | 19.25 | 18.49 | 23.63 | 23.57 |
| vb_swap100ft | samr100ft instead of r293 | 16.51 | 21.37 | 19.44 | 18.92 | 24.24 | 22.89 |
| vb_swap100 | samr100 instead of r293 | 16.33 | 21.39 | 19.84 | 18.92 | 24.03 | 22.75 |

The CV gain is broad: vb_addboth FLAG heard -0.8 / -1.0, MAV heard -1.0 / -0.5, MAV unheard -1.2 / -0.6, Vox unheard
-0.9 / +0.2 (gender / no_gender). FLAG and MAV identities are not in VoxCeleb2, so the gain is not encoder leakage from
the VoxCeleb2-fine-tuned model. The estimator does not move (all within +-0.4, a tie); ng_bn improves a little with
both (18.49). Confirmation on seeds 10-14 (`sweeps/c_vb2enc2.yaml`) and an unattended full family of the best "add"
variant (`sweeps/chain_vb2.sh` -> `f_vb2.sh`, log `runs/chain_vb2.out`) started 23:40.

Confirmation, seeds 10-14 (ref c_loo_mavv3 CV 16.84 / EST 21.08):
| run | CV | EST | ng_en | ng_bn | g_en | g_bn | dCV (s0-2, s10-14) | dEST (s0-2, s10-14) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| c_vb_add100 | 16.55 | 21.27 | 19.44 | 19.06 | 23.42 | 23.16 | -0.53, -0.29 | +0.13, +0.19 |
| c_vb_add100ft | 16.59 | 21.19 | 19.25 | 18.78 | 23.42 | 23.30 | -0.61, -0.25 | +0.01, +0.11 |
| c_vb_addboth | 16.18 | 21.54 | 19.44 | 18.92 | 24.24 | 23.57 | -0.92, -0.66 | +0.21, +0.46 |
The CV gain holds on both seed sets; the estimator is a tie or slightly worse (both: +0.3 mean, mostly g_en). The more
the head relies on the new encoders, the better local CV and the worse the estimator: a CV-vs-dev divergence (our
CV identities are VoxCeleb/MAV-like celebrities from YouTube, as is VoxBlink2; the FLAG dev lists may differ).
Picked by the chain rule: add100ft (sum -0.74, mean dEST +0.06) -> family `fam6_add100ft` running 00:03.

Family `fam6_add100ft` (no MAV v3 + vb2_samr100ft in every member), 2026-10-13 00:22:
| system | holdout CV | EST holdout | EST full | ng_en | ng_bn | g_en | g_bn (full) |
|---|---:|---:|---:|---:|---:|---:|---:|
| p020 fam6_v4_5050 | 16.55 | 21.87 | 21.29 | 19.05 | 19.06 | 23.63 | 23.43 |
| fam6_nomav3 | 16.61 | 21.77 | 21.37 | 19.64 | 18.92 | 23.63 | 23.30 |
| fam6_add100ft | **15.98** | 21.66 | 21.21 | 19.44 | 18.21 | 24.03 | 23.16 |
Best family CV so far (-0.57 vs p020); estimator a tie (-0.08 full, -0.21 holdout): better Bangla cells, worse g_en.
Zip `subs/tailor_v5_fam6_add100ft_full.zip` (not frozen, not in the ledger; CodaBench only if the user wants it).

## B4. Attribute analysis, 2026-10-13 (`b4_attr.py`, tables `analysis/b4_attr.md`)
Per-pair scores from the fixed attribute models only (MiVOLO face age/gender, audeering voice age/gender, voice age
mapped to the face scale on training ids). EST = estimator, not CodaBench.
| scorer | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| gender only | 43.17 | 41.33 | 33.93 | 33.00 | 48.88 | 49.52 |
| age only | 34.47 | 40.36 | 38.69 | 41.82 | 37.88 | 43.05 |
| gender + 0.5 age (w on CV) | 28.45 | 34.55 | 25.99 | 29.02 | 39.31 | 43.87 |
| p020 holdout family | 16.55 | 21.87 | 20.04 | 19.35 | 24.24 | 23.84 |
| p020 holdout, no cues | 17.38 | 21.61 | 21.43 | 17.35 | 25.05 | 22.62 |
| p020 all ids | - | 21.29 | 19.05 | 19.06 | 23.63 | 23.43 |
| p020 all ids, age cue off | - | 21.82 | 20.93 | 18.35 | 25.25 | 22.75 |
| fam6_add100ft all ids | - | 21.21 | 19.44 | 18.21 | 24.03 | 23.16 |
| fam6_add100ft all ids, age cue off | - | 21.21 | 20.04 | 16.93 | 25.66 | 22.21 |
Findings:
1. Two attribute predictors and no training reach EST 34.55 (no_gender lists 26-29): better than the organisers' FOP
   baseline (36.92 dev). A large part of "face-voice association" on these lists is gender + age agreement.
2. The trained system leans on the same cues: on CV, its EER on attribute-MATCHED negatives (same predicted gender,
   |age gap| <= 5 y; 8-27% of negatives) is 31.1 vs 13.7 on mismatched ones (p020). FLAG/MAV cells go from 10-17 to
   28-33; the Vox cells stay low (8-11 for p020), consistent with VoxCeleb2 identities being known to the pretrained
   voice encoders (r293 trained on VoxCeleb2 dev), so the Vox CV cells overstate identity-level association.
3. The learned embedding alone ("no cues") already carries most of the attribute information (CV 17.38 vs attrs 28.45).
   The explicit cues: gender cue small (+-0.4); AGE cue helps the English lists (ng_en -0.6 to -1.9, g_en -0.8 to -2.4)
   and hurts the Bangla lists (ng_bn +0.7 to +2.3, g_bn +0.7 to +1.2), in all four families (2 holdout, 2 all-ids).
4. Training data does not explain the Bangla effect: calibrated voice age vs face age per language (VoxCeleb2 dev):
   en MAE 5.3 y (r 0.82), hi 5.7 (0.80), ur 6.4 (0.79), ta 4.2 (0.71), mav Urdu 5.7 (0.89). South Asian speech is not
   worse. VoxBlink2 is worse for every language (r 0.4-0.6; one 480p frame per clip). So "age cue off on Bangla lists"
   rests only on the 30 dev identities (all four families share them): an open user decision, overfitting risk.
   Candidate zips (dev only, not frozen): `subs/tailor_v5_fam6_add100ft_full_noagebn.zip` EST 20.65 (19.44 / 16.93 /
   24.03 / 22.21), `subs/tailor_v5_p020_noagebn.zip` EST 20.95. The rule uses only list metadata (language of the
   list, like the track), the same for every pair; eval lists carry the same metadata.

## CodaBench p021 (2026-10-13, relayed by the user): 17.69 (13.69 / 14.22 / 19.96 / 22.89), new best by 0.14 (tie)
fam6_add100ft_full = no MAV v3 + vb2_samr100ft. Frozen locally `p021_fam6_add100ft_full` (verified), ledger p021.

## B4b. Cue variants on p021 (`b4_cues.py`, `analysis/b4_cues.md`), 2026-10-13
| variant | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| p021 as submitted | 15.98 | 21.21 | 19.44 | 18.21 | 24.03 | 23.16 |
| age cue off on Bangla lists | (15.98) | **20.65** | 19.44 | 16.93 | 24.03 | 22.21 |
| gender cue off on Bangla lists | (15.98) | 21.25 | 19.44 | 18.35 | 24.03 | 23.16 |
| both cues off on Bangla lists | (15.98) | 20.69 | 19.44 | 17.07 | 24.03 | 22.21 |
| no age cue | 16.82 | 21.21 | 20.04 | 16.93 | 25.66 | 22.21 |
| age cue gated by voice-age model disagreement (t=20, on CV) | 16.12 | 21.26 | 19.44 | 18.35 | 24.24 | 23.02 |
| ridge voice age (language-free) | 15.80 | 20.97 | 19.44 | 17.78 | 24.44 | 22.21 |
It is the AGE cue, not the gender cue. The disagreement gate does not find the bad pairs. The ridge voice age
(embedding regressor, training ids only) is a little better on both CV and EST without any language rule, but within
the noise seen in tailor_v2 (+-0.35). Zips for CodaBench: `subs/tailor_v5_fam6_add100ft_full_noagebn.zip` (20.65),
`subs/tailor_v5_p021_ridgeage.zip` (20.97).

## CodaBench p022 (2026-10-13, relayed by the user): 17.42 (13.69 / 13.94 / 19.96 / 22.07), new best
= p021 with the age cue only on English lists (`subs/tailor_v5_fam6_add100ft_full_noagebn.zip`). English cells
identical to p021 (as they must be); ng_bn -0.28, g_bn -0.82 (estimator predicted -1.28 / -0.95). The Bangla age-cue
effect is real on CodaBench, smaller than the estimator said. Frozen `p022_fam6_add100ft_full_agecue_en` with
`--score-override "{age_agree: {langs: [English]}}"` (new: `tv1.score` `age_agree.langs`, `tv2.system` score_override),
verified against the uploaded zip (1e-6). The ridge-age zip (`subs/tailor_v5_p021_ridgeage.zip`, EST 20.97) was not
uploaded.

## C1. Attribute-matched negatives in training, 2026-10-13: NEGATIVE (`sweeps/c1_attr.yaml`, `c1_matched.py`)
p022 recipe (no MAV v3 + vb2_samr100ft, age cue on English lists only), seeds 0-2, 2-head family. New trainer options
(`tv2.train`): `attr_neg {w, band}` = extra SupCon term whose negatives are only same-gender identities within band
years (identity age = mean MiVOLO face age of training rows); `attr_batches {p, band}` = fraction p of batches drawn
from one anchor's gender + age band. cv_matched / cv_mismatched = CV EER on attribute-matched / mismatched negatives.
| run | CV | EST | ng_en | ng_bn | g_en | g_bn | cv_matched | cv_mismatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c1_ref | 16.32 | 20.65 | 19.25 | 17.78 | 23.22 | 22.34 | 33.07 | 13.68 |
| c1_wg03 (gender-only term) | 16.30 | 20.59 | 19.25 | 17.78 | 23.01 | 22.34 | 33.11 | 13.65 |
| c1_an03_b5 | 16.40 | 20.82 | 19.44 | 18.07 | 23.42 | 22.34 | 32.92 | 13.80 |
| c1_an10_b5 | 16.45 | 20.95 | 19.84 | 18.21 | 23.42 | 22.34 | 32.72 | 13.79 |
| c1_an03_b10 | 16.41 | 20.77 | 19.44 | 18.07 | 23.22 | 22.34 | 32.84 | 13.72 |
| c1_ab25_b5 | 16.30 | 20.93 | 19.64 | 17.64 | 23.42 | 23.02 | 33.26 | 13.71 |
| c1_ab50_b5 | 16.36 | 20.79 | 19.44 | 18.21 | 23.01 | 22.48 | 33.25 | 13.70 |
| c1_ab25_an03 | 16.35 | 21.06 | 19.64 | 18.21 | 23.63 | 22.75 | 33.20 | 13.61 |
Nothing moves: overall CV within 0.15, EST within 0.4 (all worse or tie), and the matched-negative EER stays at
32.7-33.3 even with 1.0 x a loss made only of matched negatives. With frozen encoder features, extra pressure on
same-gender, same-age negatives does not find more identity information. Reading for the paper: on these features the
face-voice association beyond gender and age is weak (~33% EER on matched negatives, i.e. about two thirds correct)
and is not limited by how the head is trained; it would need features that carry it (region/accent, as the South
Asian data and the B1 NAP result suggest), not a different loss. Not used.

## D. Fusion and loss study (USER REQUEST 2026-10-13; plan PLAN.md section D, rules `d_select.py`)
Started 2026-10-13 17:16 (`sweeps/chain_d.sh`). Two probe workers side by side were 5-20x slower each on this GPU under
WSL, so the chain uses one worker; the screen restarted 18:04 after the fix below. Results: `analysis/d_study.md`.

### D0. Score-level fusion of the 4 p022 members (`d_scorefuse.py add100ft`, `analysis/d_scorefuse.md`): no gain
| method | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| mean (= p022, self-check passes) | 15.98 | 20.65 | 19.44 | 16.93 | 24.03 | 22.21 |
| znorm (CV impostor statistics) | 16.01 | 20.67 | 19.25 | 17.07 | 24.03 | 22.34 |
| cvw (per-track 0.1 grid on CV) | 15.83 | 20.76 | 19.25 | 17.35 | 24.24 | 22.21 |
| lr (per-track logistic regression on CV) | 16.15 | 20.72 | 19.44 | 17.21 | 24.03 | 22.21 |
Equal weights are as good as anything fitted on CV: the members are close in quality and their errors correlate.

### Reproducibility fix (2026-10-13 18:00), and a free noise measurement
The first D trainer drew the face and voice rows before running either tower, and split the SupCon loss into two
halves, so with default settings it was not bit-identical to the trainer before D. The same random numbers went to
different uses, which is equivalent to a different seed. Fixed: outside mixup the loop draws, embeds, draws, embeds
as before, and with no main-loss option the loss is `masked_supcon` itself. Checked: weight checksums of the d_ref head
equal the HEAD trainer after 1 and 300 steps (44014.067784123 both). The screen restarted with this code; the 3 rows
from before the fix are kept as `dx_neworder_*` in results.csv. Same config, different random stream:
dx_neworder_ref CV 16.43 / EST 20.79 vs c1_ref 16.32 / 20.65 (+0.11 / +0.14), consistent with the noise scales in the
selection rule (0.15 CV, 0.35 EST). The restarted d_ref should reproduce c1_ref exactly.

### D1. Screen (2026-10-13 18:04-20:39, seeds 0-2, probe family; full table `analysis/d_study.md`)
Reference d_ref = c1_ref exactly (CV 16.32 / EST 20.65). Passed (z <= -1, dCV <= +0.10, dEST <= +0.30), best first:
d_siglip 15.91 / 20.41 (z -3.42), d_ltau 15.80 / 20.78 (-3.10), d_tau04_dim128 16.02 / 20.68 (-1.91), d_rkdx 16.06 /
20.68 (-1.65), d_rkds 16.08 / 20.67 (-1.54), d_hcl 16.20 / 20.57 (-1.03; 6th, outside the cap of 5 for confirmation).
Ties (|z| < 1): d_ls, d_late_blk, d_late, d_bgate, d_ema (best g_bn 21.93), d_margin, d_steps8k, d_mlp (best ng_bn
16.79, EST +0.35), d_gadv, d_unif. Worse: d_mixup, d_intra, d_hb03, d_batch1024, d_aug, d_proxy, d_bdrop25.
Readings:
- Every passer changes the contrastive objective or its temperature; no fusion architecture passes. Richer fusion
  overfits the training domain: d_gated CV -0.30 but EST +2.35, d_attn +1.59 / +2.58, d_adapter -0.40 / +0.65.
  Plain concatenation into one linear map is as good as anything here.
- The relation-structure term helps equally with a cross-modal teacher (rkdx) and with the tower's own input (rkds):
  the gain is from keeping the encoders' similarity structure, not from cross-modal transfer. Not a novelty claim.
- d_xbm (cross-batch memory 4096 from 25% of steps) breaks training: loss 3.1 -> 6.4 when the memory starts, CV 21.10,
  EST 28.28, all seeds and both heads. Likely drift of stale embeddings in a fast-moving linear head (lr 1e-3);
  a bug is not ruled out (not investigated).

### D2. Confirmation (seeds 10-14, reference dc_ref CV 16.59 / EST 20.77) and combinations
| run | CV | EST | ng_en | ng_bn | g_en | g_bn | dCV | dEST | z | screen z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dc_d_siglip | 16.03 | 20.49 | 19.25 | 17.64 | 22.40 | 22.68 | -0.56 | -0.28 | -4.53 | -3.42 |
| dc_d_rkds | 16.16 | 20.51 | 19.64 | 17.78 | 22.00 | 22.62 | -0.43 | -0.26 | -3.61 | -1.54 |
| dc_d_ltau | 16.01 | 20.92 | 19.44 | 17.78 | 22.20 | 24.25 | -0.58 | +0.15 | -3.44 | -3.10 |
| dc_d_rkdx | 16.16 | 20.77 | 19.44 | 18.21 | 22.40 | 23.02 | -0.43 | 0.00 | -2.87 | -1.65 |
| dc_d_tau04_dim128 | 16.28 | 20.73 | 19.44 | 17.78 | 23.22 | 22.48 | -0.31 | -0.04 | -2.18 | -1.91 |
| dk_siglip+rkds | 17.03 | 21.01 | 20.63 | 17.50 | 23.01 | 22.89 | +0.44 | +0.24 | | |
| dk_siglip+rkds+tau04_dim128 (tau unused by siglip: = +dim128) | 18.04 | 21.37 | 20.83 | 17.35 | 24.13 | 23.16 | +1.45 | +0.60 | | |
All five confirm. SigLIP is the only one better on both numbers in both seed sets; its gain sits on g_en (screen 22.00,
confirm 22.40 vs 23.22 / 23.42). The learned temperature costs g_bn in both seed sets (23.98, 24.25 vs 22.34, 22.75).
Gains do not add: siglip + rkds (w 0.5, tuned for SupCon whose loss is ~3; the siglip loss is ~7) is worse than either
alone. Final pick by the rule: d_siglip -> family fam6_d1 (p022 recipe + model.loss=siglip), started 21:41.

### D3. Final family fam6_d1 = p022 recipe + model.loss=siglip (2026-10-13 21:41-21:57)
| family | CV (holdout) | EST (all ids) | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| p022 (fam6_add100ft, age cue English only) | 15.98 | 20.65 | 19.44 | 16.93 | 24.03 | 22.21 |
| fam6_d1 (+ siglip) | 15.64 | 20.38 | 19.44 | 16.50 | 23.22 | 22.34 |
Every holdout member gains CV 0.39-0.51 (r100_clip 16.45 -> 15.94, r100_fc7_clip 16.57 -> 16.18, mlp 17.43 -> 16.99,
farl_cliph 17.22 -> 16.81). The family gains less (-0.34 CV, -0.27 EST): the members' errors correlate more. Gains on
ng_bn and g_en, g_bn +0.13. The mlp member is less stable under siglip (CV per seed 17.85 / 17.41 / 16.79).
Score-level fusion of the d1 members (D0 method): mean 20.38, znorm 20.43, cvw 20.48, lr 20.52: equal mean again best.
Frozen as p023_fam6_d1_siglip_full (verified, members within 5e-8), zip subs/tailor_v5_fam6_d1_siglip_full.zip.

### D summary
27 head variants on one recipe, pre-registered selection. Only changes to the contrastive objective help; the SigLIP
sigmoid loss is the one change better on CV and on the estimator in two seed sets and in the 4-member family. Fusion
architectures (gate, attention, per-encoder projections, adapters, block dropout) do not help: plain concatenation
into one linear map is as good or better, and the input-dependent ones overfit the training domain (EST +2.3 to +2.6).
Gains do not add (siglip + relation term is worse than either). Score-level fusion adds nothing over the equal mean.

## CodaBench p023 (2026-10-13, relayed by the user): 17.14 (13.69 / 14.08 / 19.14 / 21.66), new best by 0.28
| cell | p022 | p023 | CodaBench delta | estimator delta |
|---|---:|---:|---:|---:|
| ng_en | 13.69 | 13.69 | 0.00 | 0.00 |
| ng_bn | 13.94 | 14.08 | +0.14 | -0.43 |
| g_en | 19.96 | 19.14 | -0.82 | -0.81 |
| g_bn | 22.07 | 21.66 | -0.41 | +0.13 |
| overall | 17.42 | 17.14 | -0.28 | -0.27 |
The overall gain matches the estimator (-0.28 vs -0.27) and the g_en gain matches exactly; the Bangla cells move by
less than 0.5 in opposite directions to the estimator (within its per-cell noise). Estimator gap -3.24. Not archived
(gain < 1-2 points).

## tailor_v5 closed (2026-10-13)
CodaBench path: p020 17.83 -> p021 17.69 (no MAV v3 + VoxBlink2-pretrained voice encoder) -> p022 17.42 (age cue on
English lists only) -> p023 17.14 (SigLIP loss). Findings, in order of weight for the paper:
1. Data attribution (A): region of the extra identities matters within VoxCeleb2 (South Asian ids, CV -1.2 vs random
   ids of the same count), not within VoxBlink2; MAV-Celeb v3 hurts.
2. Attributes (B4, C1): gender + age alone give EST 34.55 (below the FOP baseline). On attribute-matched negatives the
   system's EER is ~31-33 vs ~14 on mismatched ones, and no training change (matched-negative losses or batches) moves
   it: with frozen encoders the association beyond gender and age is weak and is not limited by the head's training.
   The age cue helps English and hurts Bangla (confirmed on CodaBench, p022).
3. Heads (D): of 27 fusion/loss/procedure variants under a pre-registered rule, only objective changes help; SigLIP is
   the one change that holds on CV, the estimator, the family and CodaBench. Fusion architectures do not help and the
   input-dependent ones overfit the training domain; score-level fusion of members adds nothing.
4. Negative results kept: voice language-shift NAP (B1), cross-modal cohort AS-norm (B2), cross-batch memory (D,
   training breaks; not investigated), gains of separate winners do not add.
Open for a next version: more VoxBlink2 regions for the region-transfer matrix (fetch resumed 2026-10-13 22:23); eval
lists arrive 11 Nov (score with p023: `tv2.evallists register eval <folder>`, extraction incl. vgen3).
