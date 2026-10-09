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

## Phase 5 (2026-10-09): bigger VoxBlink2 snapshot, region test, learned voice age
Snapshot `rows_snapshot={voxblink2: {voice: 12686, face: 12714}}` (3,313 VoxBlink2 speakers vs 1,314 for p016).
| Run | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| fam6_cvtop4_l12 (p016 rows, holdout) | 17.88 | 23.73 | 21.83 | 20.06 | 27.70 | 25.34 |
| fam6_vb2 (holdout) | **17.41** | 23.58 | 20.83 | 19.91 | 26.88 | 26.70 |
| fam6_cvtop4_l12_full (= p016) | | 23.23 | 21.23 | 19.91 | 26.17 | 25.61 |
| fam6_vb2_full | | 23.15 | 20.83 | 19.49 | 26.27 | 26.02 |
| fam_vb2_full_top3 (no MLP head) | | 23.06 | 20.44 | 19.35 | 25.87 | 26.57 |
- More VoxBlink2 identities: CV -0.47, estimator flat (all member changes within +-0.4). Not submitted.

Region test (head p2r1_fn_r100_clip_l12, same snapshot, `train.keep_ids`; VoxBlink2 limited to 608 speakers):
| VoxBlink2 ids | CV | FLAG ng | FLAG g | MAV heard g | EST | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| 608 South Asian (hi ur ta te ml mr gu pa ne si kn sd) | **17.69** | **11.26** | **18.01** | **21.15** | 23.49 | 25.75 |
| 608 random others | 18.90 | 12.68 | 19.43 | 22.90 | 23.91 | 27.11 |
| all 3,313 | 18.24 | 12.56 | 18.25 | 21.75 | 23.43 | 26.43 |
- South Asian identities help the South Asian lists (FLAG, MAV v1 Urdu) far beyond seed noise (CV -1.2 vs random,
  seed std about 0.15); 608 of them match all 3,313 on the estimator. -> the fetch now takes South Asian language
  folders first (`--first-langs`, 7,152 new speakers queued; Bengali stays excluded). Share test: below.

South Asian share (`train.id_groups`: 1,063 ids = VoxBlink2 South Asian 608 + VoxCeleb2 dev with South Asian LID 455;
their share taken from vox2dev / vox2test / voxblink2):
| Run | sa share | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p2r1_fn_r100_clip_l12_vb2 | 0 | 18.24 | 23.43 | 20.63 | 19.77 | 26.88 | 26.43 |
| sa_s10 | 0.1 | 17.85 | 23.26 | 20.24 | 20.20 | 26.99 | 25.61 |
| **sa_s20** | 0.2 | **17.58** | **22.83** | 20.44 | 20.20 | 25.87 | 24.80 |
| sa_s30 | 0.3 | 17.59 | 23.43 | 21.63 | 20.34 | 26.07 | 25.68 |
| fam6_vb2 (holdout) | 0 | 17.41 | 23.58 | 20.83 | 19.91 | 26.88 | 26.70 |
| **fam6_sa20** (holdout) | 0.2 | **16.95** | **22.70** | 20.83 | 19.06 | 26.27 | 24.66 |
| fam3_sa20 (holdout, no MLP head) | 0.2 | 16.99 | 22.56 | 20.44 | 19.63 | 25.66 | 24.52 |
| fam6_vb2_full | 0 | | 23.15 | 20.83 | 19.49 | 26.27 | 26.02 |
| **fam6_sa20_full** (system p017) | 0.2 | | **22.24** | 20.24 | 19.06 | 24.85 | 24.80 |
- Every member improves on both CV and EST except the MLP head (EST -0.1 to -0.9, CV -0.3 to -0.7). The family gain
  (-0.9 EST, -0.5 CV) is the first real step since p016. Frozen as p017 (4 heads, structure fixed before seeing the
  family numbers; fam3 not chosen to avoid dev selection).
- Which ids carry it (single head, sa share 0.2; sa_s20 = 17.58 / 22.83): VoxBlink2 South Asian only (608 ids, at most
  3 clips each) 18.10 / 23.66 (worse than no share: few clips per oversampled id); looser VoxCeleb2 LID rule (+21 ids)
  17.55 / 22.86; + MAV v1 and v2 in the group (share 0.25) 17.85 / 22.88; + MAV v2 only 17.69 / 22.89. The gain comes
  from South Asian ids with MANY clips (VoxCeleb2 dev) -> fetch cap raised to 6 clips per speaker (still breadth-first).

Learned voice age (`score.age_agree.voice: ridge`, tv1.attrs.fit_voice_age: ridge from r293+ECAPA+r34+aud24_l12 to the
identity's mean MiVOLO face age, training rows only): held-out clip r 0.85 vs 0.77 for the audeering age. Rescored
(`tv2/rescore.py`, saved models, no retraining): single head w 0.06 18.18 / 23.14 (base 18.24 / 23.43), w 0.10
18.34 / 23.46, w 0.15 18.81 / 24.12; family holdout 17.52 / 23.23 (base 17.41 / 23.58), family full EST 23.48 (base
23.15). Inconsistent (+-0.35 = noise): DROPPED, the code stays as an option.

## Phase 4: FaceNet tail fine-tuning (2026-10-09, `tv2/ft_face.py`, `configs/ft_facenet.yaml`) -> DROPPED
Best single head (fn + r100 + CLIP-L; voices r293 + ECAPA + r34 + aud24_l12), 3 seeds, holdout CV; the facenet block is
recomputed from the JPEG dump through a cached frozen trunk (input -> mixed_7a, 22.5 GB, parity cos 0.99975 vs the
cached facenet embedding); BN statistics and dropout frozen. Data: VoxBlink2 snapshot 12,714 face / 12,686 voice rows
(2,9k speakers, vs 1,3k for p016). LP-FT = stage 2 starts from the twin's head (1,500 steps, head lr 1e-4).
| Run | trains | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---|---:|---:|---:|---:|---:|---:|
| ftf_twin (frozen) | none | 18.29 | **23.20** | 20.63 | 19.49 | 27.09 | 25.61 |
| ftf_b8 (LP-FT lr 1e-5) | block8 + linear/bn | 18.50 | 23.28 | 20.63 | 20.06 | 27.09 | 25.34 |
| ftf_b8 WiSE 0.5 | | 18.28 | 23.26 | 20.24 | 19.91 | 27.29 | 25.61 |
| ftf_b8_hi (LP-FT lr 1e-4) | block8 + linear/bn | 18.19 | 23.77 | 21.03 | 19.63 | 27.29 | 27.11 |
| ftf_b8_hi WiSE 0.5 | | 18.32 | 23.43 | 20.63 | 20.06 | 27.29 | 25.75 |
| ftf_r32_reg (LP-FT 3e-5, L2-SP 0.1, distill 1.0) | repeat_3[3:] + block8 + linear/bn | 18.38 | 23.30 | 20.44 | 19.77 | 27.09 | 25.89 |
| ftf_r32_reg WiSE 0.5 | | 18.34 | 23.26 | 20.63 | 19.63 | 27.29 | 25.48 |
| ftf_joint (head from scratch, lr 1e-5, 4,000 steps) | block8 + linear/bn | **18.03** | 23.20 | 20.04 | 19.63 | 27.09 | 26.02 |
| family twin + joint | | 17.94 | 23.02 | | | | |
- No variant beats the twin on the estimator; stronger updates trade MAV-heard CV for worse unseen/Bangla dev (b8_hi:
  g_bn +1.5). The twin + joint family gain (-0.18) is the size any second member gives. Third encoder fine-tune
  (CLIP-L, r34, FaceNet) without a held-out gain: encoder fine-tuning is closed.
- Side result: the twin alone (one head, bigger VoxBlink2 snapshot) = 23.20 vs 23.31 for the same head on the p016 rows
  (within seed noise). The bigger snapshot helps CV clearly, the estimator little (see fam6_vb2 below).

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
