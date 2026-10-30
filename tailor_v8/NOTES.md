# tailor_v8: same-segment face/voice pairing (2026-10-29, USER: "Run it. maybe run it as tailor v8")

Up to tailor_v7 every training pair was a random face row and a random voice row of the same identity, drawn
independently (almost never from the same recording). The organisers' FLAG train list (`train_English.txt`, 6,485
rows) says exactly which face frame belongs to which voice segment, and VoxCeleb2 (clip uid) and VoxBlink2 (segment
uid) store each face with its own speech clip. Dev/eval positives are most likely built the same way (a face frame +
the voice of its segment). tailor_v7 E11 tested video-level pairing on external sources only (one head, sv100:
CV 16.22 / EST 21.27 vs 15.94 / 21.50, a tie).

Code (tailor_v2/tv2/train.py, tests in tests/test_heads.py): `train.same_video: p` + `train.pair_level: segment`
(+ optional `train.pair_groups`): for a fraction p of batch identities the voice row is drawn from the face row's own
segment links: FLAG = the train list pairs (hashed to sha1, cached `tailor_data/work/flag_train_pairs.parquet`),
VoxCeleb2 dev/test = same clip uid, VoxBlink2 = same segment uid, MAV-Celeb / VoxCeleb1 test = same video. Coverage
(s2 snapshot): FLAG 6,041 / 6,041 face rows, VoxCeleb2 all but 4, VoxBlink2 32,325 / 32,555, MAV all (video level).
16 of 7.3 M links joined two identities (MAV v2/v3 files filed under two ids) and are dropped.

## Plan (`sweeps/v8_seg.sh`; one GPU process; p025 recipe otherwise unchanged)
1. Probes, one head p2r1_fn_r100_clip_l12 vs e9_ref 15.94 / 21.50 (probe rule): seg100 (all sources), seg50,
   seg100 FLAG only (pair_groups [flag]).
2. Full level (USER request, run whatever the probes say): the 8 p025 members with seg100, holdout + full
   (tags s8 = own faces, s8pe = + pe_core_l14), family fam8_seg (8 members, both tracks).
   Rule vs p025 (holdout CV 15.44, full estimator 20.80): replace if both better with estimator gap > 0.35; both
   better by less = upload candidate for the user.

## Result (2026-10-29 03:57; CV / estimator, not CodaBench) -> NEGATIVE (tie)
Probes (one head vs e9_ref 15.94 / 21.50):
| run | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| v8_seg100 (all sources) | 16.29 | 21.50 | 19.64 | 19.63 | 23.01 | 23.71 |
| v8_seg50 | 16.15 | 21.50 | 19.44 | 19.77 | 22.81 | 23.98 |
| v8_seg100_flag (FLAG train pairs only) | 16.06 | 21.65 | 19.64 | 19.77 | 23.22 | 23.98 |
Family (8 p025 members retrained with seg100, equal mean, both tracks):
| system | holdout CV | CV FLAG ng / g | holdout EST | full EST | full ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| p025 fam8_mix | 15.44 | 11.49 / 17.77 | 21.09 | 20.80 | 19.44 | 17.92 | 22.81 | 23.02 |
| fam8_seg | 15.53 | 10.90 / 18.36 | 20.67 | 20.96 | 19.25 | 18.07 | 23.01 | 23.50 |
- By the rule (holdout CV + full estimator vs p025): CV +0.09, estimator +0.16: NEGATIVE.
- The holdout family is -0.42 on the estimator, but the full family (the one that would be uploaded) is +0.16:
  p025 gains 0.29 from holdout to full, fam8_seg loses 0.29. Differences of this size between two training runs
  of comparable systems are estimator noise; same-segment pairing is a tie. p025 stays.
- Exact FLAG pairs alone do not help (one head 16.06 / 21.65): the model learns nothing from the shared segment
  that transfers to the dev lists.
- Post-hoc check (USER: "Do the cheap test first"; not pre-registered): fam16_p025_seg = p025's 8 + the 8 seg members,
  equal mean: holdout CV 15.42 (p025 15.44), estimator holdout 20.93 (21.09), full 20.98 (20.80;
  19.05 / 18.35 / 23.22 / 23.30). NEGATIVE: full estimator worse, CV flat.

## Face encoder check (2026-10-29, USER: "Go"; CPU + a short GPU benchmark, nothing extracted)
Already extracted and tested face encoders: VGGFace fc7, SE-ResNet-50, FaceNet, ArcFace r50/r100, AdaFace ir50/ir101,
CLIP L/14, OpenCLIP H/14, FaRL B/16, DINOv2 L/14, SigLIP2 So400m, PE-Core L/14 336, DFN5B H/14, MetaCLIP2 H/14.
Not tried: PE-Core G/14 448 (`timm/vit_pe_core_gigantic_patch14_448.fb` @ fb096c09d13bd2e3827aed4dbdffb8a6b8e0c10b,
Apache-2.0, not gated, 1.88 B vision params, 1280-d, same data family as PE-Core L), SigLIP2 giant/16 384
(Apache-2.0; SigLIP2 So400m was weak alone: 18.59), DINOv2 giant (DINOv2 L was the weakest: 21.76).
PE-Core G on the RTX 4070, fp16: 10-11 img/s at 448 (7.6 GB). Face-face verification EER on 1,644 FLAG train faces
(25 per identity, 70 ids; proxy only, not cross-modal): PE-Core L 336 (cache) 12.14; PE-Core G 448 13.17,
G 336 11.19 (18.4 img/s), G 224 13.04 (42.1 img/s; timm dynamic_img_size, pos-embed interpolated).
Faces needed: 748k rows over all sources, ~650k without mavv2, mavv3, nym_aug_faces (unused in training):
~10 h at 336, ~4.3 h at 224.

## E2. PE-Core G face encoder (2026-10-29, USER: "continue on full force"; `sweeps/v8_peg.sh`, `runs/v8_peg.out`)
New pass `fgen4` (`tailor_v0/tailor/general4.py`): `pe_core_g14`, PE-Core G/14 at 336 px (dynamic_img_size), CLIP
projection, 1280-d, L2, fp16; declared in docs/declarations.md. All face sources are extracted, mavv2/mavv3/nym_aug_faces
included (they are rows of the face bank although batches never draw them). Fixed in advance:
- probes, one head (E6 recipe): G alone, ref + G, ref + L + G; compare ref 15.94 / 21.50, ref + L 15.62 / 21.18.
- members g_peg (+G) and g_pelg (+L+G) on the p024 recipe, holdout + full; families fam8_peg (e_s2 + g_peg),
  fam8_lg (g_pe + g_peg), fam12_peg (e_s2 + g_pe + g_peg), fam8_pelg (e_s2 + g_pelg) vs p025 (15.44 / 20.80).
Extraction 2026-10-29 19:12 - 10-30 06:38, 748k faces, 18.6 faces/s, 0 errors. The chain stopped at a WSL restart
(C: full: the bank cache `tailor_v1/cache` grew by ~65 GB for the 9 new face sets, 265 GB total) and was resumed with
`sweeps/v8_peg_resume.sh` (USER: "DO the remaining first").
| probe (one head) | CV | EST | ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|
| ref | 15.94 | 21.50 | | | | |
| ref + PE-Core L (E6) | 15.62 | 21.18 | 19.25 | 19.49 | 22.00 | 23.98 |
| PE-Core G alone | 17.70 | 24.47 | 21.43 | 21.62 | 24.44 | 30.38 |
| ref + G | 15.52 | 21.78 | 19.44 | 20.20 | 22.40 | 25.07 |
| ref + L + G | 15.24 | 21.70 | 19.25 | 20.06 | 22.40 | 25.07 |
| family | holdout CV | holdout EST | full EST | full ng_en | ng_bn | g_en | g_bn |
|---|---:|---:|---:|---:|---:|---:|---:|
| p025 fam8_mix (e_s2 + g_pe) | 15.44 | 21.09 | 20.80 | 19.44 | 17.92 | 22.81 | 23.02 |
| **fam8_peg (e_s2 + g_peg)** | **15.30** | 21.10 | **20.61** | 19.05 | 18.49 | 22.00 | 22.89 |
| fam8_lg (g_pe + g_peg) | 15.38 | 21.41 | 20.79 | 18.85 | 18.21 | 22.61 | 23.50 |
| fam12_peg (e_s2 + g_pe + g_peg) | 15.17 | 21.08 | 20.84 | 19.25 | 18.35 | 22.61 | 23.16 |
| fam8_pelg (e_s2 + g_pelg) | 15.16 | 21.20 | 20.86 | 19.25 | 18.49 | 22.40 | 23.30 |
- Rule vs p025: fam8_peg is better on CV (-0.14) and full estimator (-0.19), both under the 0.35 gap: an upload
  candidate, not a replacement (holdout estimator 21.10 = tie). ng_bn is worse (+0.57), the other three cells better.
  The others tie (estimator +0.04 to -0.01) while CV improves by up to 0.28: G helps CV, not the estimator.
- Frozen as `cand_fam8_peg` (tailor_data/systems, verified: members within 1.1e-7, zip within 1e-6),
  zip `subs/tailor_v8_fam8_peg_full.zip` (sha1 cfb11cbdd7d320d15dced998182e2a633a2300a1). Not uploaded. Eval path: the
  eval lists would also need the fgen4 pass (tv2/evallists.py does not run it yet).

## Disk cleanup (2026-10-30, USER: "do cleanup")
`tailor_v1/cache` (derived training banks, rebuilt automatically from tailor_data/features when a run needs them):
74 combination files deleted (265 -> 78 GB). Kept: the 4 p024 member face sets, each + pe_core_l14 and + pe_core_g14
(p024, p025, cand_fam8_peg), the p024 voice set, voicewin, dev_pairs. Extracted features were not touched.
Linux disk 518 -> 331 GB used; C: only gains the space after `sudo fstrim -av` + Windows `compact vdisk` (user).

## CodaBench p026 (2026-10-30, relayed by the user): fam8_peg = 16.82, NEW BEST
ng_en 13.29, ng_bn 13.80, g_en 18.94, g_bn 21.25 (p025: 13.69, 13.37, 18.94, 21.80 = 16.95): -0.13. The estimator
predicted the same order (20.61 vs 20.80) and the same cell pattern (ng_bn worse, ng_en and g_bn better).
Frozen as `p026_fam8_peg` (`tailor_v2/SYSTEMS.md`). REFERENCE for the next phases: holdout CV 15.30, full estimator
20.61, CodaBench 16.82; the rule (both better, estimator gap > 0.35 to replace) is now applied against p026.
