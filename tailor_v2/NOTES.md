# tailor_v2 notes (newest first)

Every head = mean of 3 seeds (`seeds: 3`), CV v3 with 502 held-out identities unless `holdout: false`.
EST = estimator (not CodaBench; about 2.6 pessimistic on p013). Plan: `PLAN.md`. Runs: `results.csv`.

## Phase 4, option 1: audeering wav2vec2 voice blocks (2026-10-08)
Extraction pass `vgen` (tailor_v0/tailor/voice_general.py) on all 15 voice sources. Probes (5 sources, held-out ids;
`analysis/probes_wespeaker_r293_...aud24_l12.md`): gender 97.6-97.7% vs r293 93.9%, but identity face-age r 0.75-0.77
(r293 0.776) and identity EER 20-24% (r293 6.2%). Added to the best single head (p2r1_fn_r100_fc7_clip, 18.94 / 25.10):
| Run | Change | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| **p4o1_a24l12** | + aud24 layer 12 | 18.77 | **23.66** | 21.03 | 19.91 | 27.29 | 26.43 |
| p4o1_a6 | + aud6 last layer | 19.06 | 24.26 | 22.02 | 20.34 | 28.51 | 26.16 |
| p4o1_a24_attr | + aud24 last layer + its age/gender heads | **18.54** | 24.33 | 21.23 | 20.48 | 28.51 | 27.11 |
| p4o1_a24 | + aud24 last layer | 18.60 | 24.47 | 21.23 | 20.48 | 28.51 | 27.66 |
| p4o1_age24 | age cue from the 24-layer model | 19.00 | 25.43 | 24.60 | 20.20 | 29.12 | 27.79 |
- Every hidden-state block helps the estimator (-0.6 to -1.4, mostly ng_en -2 to -3); CV flat. Each gain alone is within
  noise, but all three point the same way. The 24-layer age cue does not help.

Families with aud24_l12 in every member (configs `configs/p4fam/`; `_full` = retrained on all identities):
| Family | Members | CV | EST | ng_en | ng_bn | g_en | g_bn | EST full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fam2_r1_g3 (before) | 9 R1m + 2 R3 on G | 18.36 | 24.71 | 23.81 | 20.63 | 26.88 | 27.52 | 24.68 |
| fam5_l12 | same 11 + aud24_l12 | 18.32 | 23.68 | 21.83 | 19.63 | 26.68 | 26.57 | 23.36 |
| fam7_r1_l12 | 9 R1m, both tracks | 18.33 | 23.78 | 21.83 | 19.63 | 27.49 | 26.16 | |
| fam8_top3_l12 | fn_r100_clip, fn_r100_fc7_clip, fn_farl_cliph | 18.19 | 23.72 | 21.23 | 20.06 | 27.29 | 26.29 | |
| **fam6_cvtop4_l12** | CV top 4: + p2r1_mlp | **17.88** | 23.73 | 21.83 | 20.06 | 27.70 | 25.34 | **23.23** |
- Every member gains 0.2 to 1.1 EST from aud24_l12; best single p2r1_fn_r100_clip_l12 CV 18.38 / EST 23.31 (full 23.08).
- Family membership barely matters (EST 23.7 +- 0.1); fam6 picked on CV. Candidate p016 = `subs/tailor_v2_fam6_l12_full.zip`
  (EST 23.23 vs p015 24.68).
- **CodaBench (2026-10-08): p016 = 19.90** (ng_en 16.27, ng_bn 15.65, g_en 23.42, g_bn 24.25); p015 20.98, p014 20.89.
  Estimator gap now -3.3 to -3.8 (was -2.6 on p013), ranking correct on all three. Frozen as system
  `p016_fam6_l12_full` (`SYSTEMS.md`): rescore verified exact.

Layer sweep (pass vgen2, `sweeps/p4_layers.yaml`, head fn+r100+CLIP-L; layer 12 = 18.38 / 23.31, reseeded 18.38 / 23.58):
l6 18.27 / 23.81, l9 18.28 / 23.87, l15 18.22 / 23.79, l18 18.14 / 24.16, l9+l15 18.19 / 23.77 (CV / EST).
- All layers tie (CV within 0.25, EST within 0.6 = seed noise). Layer 12 stays.

## Phase 4: WeSpeaker r34 fine-tuning (2026-10-08, `tv2/ft_voice.py`, `configs/ft_r34.yaml`) -> DROPPED
Best single head (fn + r100 + CLIP-L; voices r293 + ECAPA + r34 + aud24_l12), 1 seed, r34 block recomputed from the
fbank dump (`tv2/dump_voices.py`, 4 s VAD speech per clip; train: random 2 s crops; eval: centre of the speech).
| Run | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| ft_twin (r34 frozen, lr 0) | **18.30** | 23.84 | 21.43 | 20.20 | 26.88 | 26.84 |
| ft_r34_lr1e5 (all r34 layers, lr 1e-5, 4,000 x 512) | 18.59 | 23.84 | 21.23 | 20.06 | 27.49 | 26.57 |
- Lower training loss (2.71 vs 2.85) but no held-out gain: same as the CLIP fine-tune of tailor_v1. Stop rule: dropped;
  partial unfreezing not tried (a milder version of the same). fbank dump deleted (regenerable in about 2 h).
- Engineering notes: 512 x 200-frame batches overflowed the 12 GB GPU into shared memory (73 clips/s); chunked
  checkpointing fixed it (471 clips/s, 4.4 GB). The dump with 12 decode workers (1.3 GB each) froze WSL once.

## Phase 3 (late): identity scaling curve (2026-10-08, `sweeps/p3_scale.yaml`, `train.id_frac`)
Same head, fraction of external identities kept (FLAG always whole; nested hash subsets):
| External ids | 12.5% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|
| CV | 20.65 | 20.08 | 20.44 | 18.94 |
| EST | 29.58 | 27.55 | 27.19 | 25.10 |
VoxBlink2 ids (1,314 now): 0% 18.49 / 26.07, 50% 19.17 / 25.90, 100% 18.94 / 25.10.
- EST still falls 2.1 from 50% to 100%: more identities should keep paying (about 1.5 per doubling). VoxBlink2 is the
  only non-English source and helps the estimator by about 1 point at 1,314 ids, so more VoxBlink2 is the data lever.

## Phase 3: effect analysis (2026-10-07; tables in `analysis/`)
- Full-data retrain of fam2: heads -0.2 to -0.7 each (R3 heads not), family 24.68 (`fam2_full`, ledger p015) vs 24.71.
- Headroom (p2r1_fn_r100_fc7_clip, seed 0, raw cosine; per-identity mean embeddings of held-out ids): CV 20.20 ->
  mean face 18.46 (-1.7), mean voice 17.40 (-2.8), both 13.34. Per-clip voice noise limits more than per-image face noise
  (FLAG gender: -3.4 voice vs -1.8 face).
- Probes (linear, held-out ids): face encoders that help cross-modal matching carry age and gender: CLIP-H age r 0.956,
  CLIP-L 0.944, FaRL 0.944, fc7 0.933 (gender 98-99.7%); identity-sharp AdaFace (age r 0.53, gender 83%) and
  ArcFace r100 (0.76) carry little; DINOv2 has no identity (EER 28.9%). Voice encoders carry less age: r293 0.867,
  r34 0.873, ECAPA-org 0.873, ECAPA-SB 0.82, WavLM 0.825. The voice side is the weaker attribute source.
- Errors (gender cells): negatives with predicted age gap < 5 y are 15-30x more often confused than > 20 y
  (FLAG 42% vs 1%, MAV unheard 46% vs 3%). Within a gender the model mostly matches age; same-age pairs are the gap.

## Phase 2: recipe x face sets (2026-10-07)
R1m = tailor_v1 recipe (linear InfoNCE 0.05) + Phase 1 data mix; R2 = nayeem NG (MLP, SupCon 0.2, hard batches 0.3,
windows 0.3, attributes); R3 = nayeem G (R2 + within-gender 0.3, hard batches 0.6, shares FLAG 0.3 / MAV 0.1 / vox2dev 0.5).
| Run | Faces | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| p2r1_fn_r100_fc7_clip | R1m fn + r100 + fc7 + CLIP-L | 18.94 | **25.10** | 24.01 | 20.77 | 28.51 | 27.11 |
| p2r1_fn_r100_clip | R1m fn + r100 + CLIP-L | **18.72** | 25.36 | 24.60 | 20.34 | 29.53 | 26.98 |
| p2r1_fn_farl_cliph | R1m fn + FaRL + CLIP-H | 19.24 | 25.35 | 24.60 | 20.34 | 27.70 | 28.75 |
| p2r1_hb03 | R1m fn + fc7 + CLIP-L, hard batches 0.3 | 19.15 | 25.44 | 23.21 | 21.48 | 28.31 | 28.75 |
| p2r1_attr | R1m + attribute inputs | 19.21 | 25.46 | 23.81 | 21.34 | 28.92 | 27.79 |
| p2r1_wg03 | R1m + within-gender 0.3 | 19.47 | 25.66 | 24.40 | 21.05 | 28.72 | 28.47 |
| p2r1_mlp | R1m MLP 1024 | 18.78 | 25.80 | 25.00 | 21.91 | 28.51 | 27.79 |
| p2r1_fn_se_clip | R1m fn + SENet + CLIP-L | 19.32 | 26.03 | 25.20 | 20.91 | 29.12 | 28.88 |
| p2r1_fn_fc7 | R1m fn + fc7 | 20.86 | 26.10 | 25.79 | 20.06 | 30.35 | 28.20 |
| p2r1_fn_r100 | R1m fn + r100 | 20.65 | 26.71 | 26.19 | 20.48 | 31.98 | 28.20 |
| p2r3_fn_r100_clip | R3 fn + r100 + CLIP-L | 19.90 | 25.73 | 24.40 | 21.05 | 27.90 | 29.56 |
| p2r3_fn_fc7_clip | R3 fn + fc7 + CLIP-L | 19.26 | 26.65 | 26.98 | 21.48 | 29.94 | 28.20 |
| p2r3_fn_r100 | R3 fn + r100 | 21.11 | 27.65 | 28.17 | 20.06 | 31.98 | 30.38 |
| p2r2_fn_r100_clip / farl_cliph / fc7_clip | R2 | 20.4-20.7 | 26.7-27.4 | | | | |

- Our recipe beats nayeem's on every face set by 1.4-1.9 (EST). CLIP-family faces help both recipes. ArcFace r100 helps
  next to CLIP (fn + r100 + CLIP 25.36 vs fn + fc7 + CLIP 25.51; all four 25.10).
- Hard batches, within-gender, attributes, MLP on R1m: neutral (within 0.3).

Families (`tv2.family`, equal weights):
| Family | NG members | G members | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fam1_r1 | 9 R1m heads | same | 18.44 | 25.13 | 23.81 | 20.63 | 27.90 | 28.20 |
| **fam2_r1_g3** | 9 R1m heads | 9 R1m + 2 R3 (CLIP) | **18.36** | **24.71** | 23.81 | 20.63 | 26.88 | 27.52 |
| fam3_all | + 3 R2 | + 3 R2 | 18.47 | 25.14 | 23.81 | 19.91 | 28.51 | 28.34 |
| fam4_top4 | top 4 | top 3 + R3 | 18.42 | 24.95 | 23.61 | 20.48 | 27.90 | 27.79 |
- fam2 + nayeem s08 (0.5/0.5, dev-only): 24.74, no gain: the v2 family already contains what s08 added.
- Next: retrain the fam2 members on all identities (holdout false) for the CodaBench candidate.

## Phase 1: data fixes (2026-10-07)
| Run | Recipe | CV | EST | vs base |
|---|---|---:|---:|---|
| v1_final (base R1) | linear InfoNCE 0.05, identity-uniform, aug on | 20.38 | 26.18 | |
| p1r1_noaug | R1 - aug | 20.40 | 26.53 | neutral |
| p1r1_nomav2 | R1 - MAV v2 | 20.72 | 26.20 | neutral |
| p1r1_clean | R1 - aug - MAV v2 | 20.61 | 26.38 | neutral |
| p1r1_clean_s1500 | clean, 1,500 steps | 20.50 | 26.15 | neutral |
| **p1r1_mix** | R1 + nayeem shares (FLAG 0.2), no aug | **19.37** | **25.51** | **-1.0 / -0.67** |
| p1r1_mix_rows | same, identities by rows | 19.20 | 25.67 | tie with mix |
| nay_t12 (base R2) | nayeem t12 recipe, shares, no aug | 21.34 | 27.48 | |
| p1r2_aug | R2 + aug | 21.60 | 28.03 | worse |
| p1r2_mav2 | R2 + MAV v2 0.05 | 21.08 | 27.57 | neutral |
| p1r2_uniform | R2, identity-uniform | 24.54 | 28.27 | much worse |
| p1r2_flag01 / flag03 | FLAG share 0.1 / 0.3 | 22.27 / 21.49 | 28.52 / 27.46 | 0.1 worse, 0.3 tie |
| p1r2_long | 2,000 steps | 21.39 | 27.10 | neutral |
| p1r2_vb02 | VoxBlink2 0.2 | 21.53 | 27.33 | neutral |

Adopted data configuration: group shares FLAG 0.2, MAV v1 0.05, MAV v3 0.05, VoxCeleb2-dev 0.5, VoxCeleb2 test 0.1,
VoxBlink2 0.1 (MAV v2 and VoxCeleb1 test unused), no FLAG augmented copies (`configs/r1m.yaml`).

## Gate 0: parity (2026-10-07)
- (a) tailor_v1 final_single through tv2: EST 26.18 (tv1 26.16), CV 20.38 (20.23). Pass.
- (b) nayeem t12_e30k recipe on tailor features: 27.48 with the CV holdout; 26.40 trained on all identities
  (nayeem: 25.74 original, re-runs 26.3-26.5). Pass. The holdout removes 14 of 70 FLAG identities; with FLAG at a
  0.2 share that costs about 1.1. Our identity-uniform recipe loses nothing (26.21 full vs 26.18).
- Consequence: choose with held-out runs (valid CV) + estimator; retrain finalists with `holdout: false`.
