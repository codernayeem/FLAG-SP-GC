# cand_c8_sh (tailor_v15, frozen 2026-11-13 15:27, verified: dev rescore zip diff 0.0)
Zip: `subs/eval/v15/cand_c8_sh.zip` (eval), `subs/v15_dev/cand_c8_sh.zip` (dev).
System: `tailor_data/systems/cand_c8_sh` (read-only; member run_dirs point at the symlink root
`tailor_v7/x8/v15/frz/runs`, keep it).

One family only: linear towers (the p2r1_sg_al618 recipe) trained with MAV-Celeb v2 (English-Hindi) added.
Members (9 run dirs), plain mean of member similarities, same members on both tracks:
- p2r1_sg_al618_mavv2_15 k1-k4 (3 seeds each) + full (6 seeds, holdout off): faces facenet + arcface_r100 + farl_b16
  + clip_vith14 + pe_core_l14 + metaclip2_g14, voices wespeaker_r293 + ecapa_sb + wespeaker_r34 + aud24_l12 +
  vb2_samr100ft + aud24_l6 + aud24_l18 + audemo_l6; InfoNCE + within-gender term, same-gender hard batches.
  Shares flag 0.2, vox2dev 0.4, sa 0.1, savb 0.1, mavv1 0.05, vox2test 0.05, voxblink2 0.05, mavv2 0.15; late phase
  (from 85%) flag 0.3, sa 0.25, savb 0.25, mavv2 0.15, rest small.
- p2r1_sg_al618_late_mav2 k1-k4 (3 seeds each): the same with late shares flag 0.2, mavv1 0.15.
Member scoring: each member's own config (gender agreement and age cue on no_gender lists only; values from earlier
training-data CV systems; no test statistics, every pair on its own, no flip).
Training data: FLAG train, VoxCeleb2 dev/test, VoxBlink2 snapshot (32,326 voice rows), MAV-Celeb v1 and v2 train
splits (declared). Frozen pretrained encoders only. No Bengali speech anywhere. Fitted numbers: none (plain mean).

| reading | ng_en | ng_bn | g_en | g_bn | mean |
|---|---:|---:|---:|---:|---:|
| eval estimator (primary), not CodaBench | 14.65 | 12.56 | 17.39 | 24.23 | **17.21** |
| eval estimator (t65_70) | 14.80 | 12.56 | 17.31 | 24.03 | **17.17** |
| dev estimator | 14.06 | 14.37 | 21.31 | 21.68 | 17.85 |
| cand_c7_l2bag eval est / t65 / dev | 15.15 | 14.57 | 17.39 | 28.17 | 18.82 / 18.66 / 17.45 |
| cand_c3_bag eval est / CodaBench | 15.66 | 14.60 | 22.01 | 27.42 | 19.92 / 20.02 |
- vs c3: -2.71 eval est (-2.55 t65), dev -0.0; vs c7: -1.61 / -1.49, dev +0.4.
- Split-seed-1 confirmation (S:mavv2_15_b1) is queued; the fold-family jackknife was negative for every identity.
