# cand_c7_l2bag (tailor_v15, frozen 2026-11-13 03:33, verified: dev rescore zip diff 0.0)
Zip: `subs/eval/v15/cand_c7_l2bag.zip` (eval), `subs/v15_dev/cand_c7_l2bag.zip` (dev).
System: `tailor_data/systems/cand_c7_l2bag` (read-only; member run_dirs point at the symlink root
`tailor_v7/x8/v15/frz/runs`, keep it).

Members (10 run dirs, 3-6 seeds each), plain mean of member similarities, same members on both tracks:
- p2r1_sg_al618 k1-k4 + full: linear towers, faces facenet + arcface_r100 + farl_b16 + clip_vith14 + pe_core_l14 +
  metaclip2_g14, voices wespeaker_r293 + ecapa_sb + wespeaker_r34 + aud24_l12 + vb2_samr100ft + aud24_l6 + aud24_l18 +
  audemo_l6; InfoNCE + within-gender term (w_wg 1), same-gender hard batches, two-phase sampling.
- p2r1_mlp_sg_al618_late_mav2 k1-k4 + full: MLP towers (hidden 1024, p_hidden 0.5, p_in 0.6), no arcface, w_wg 2,
  5000 steps; training shares flag 0.3, vox2dev 0.25, sa 0.15, savb 0.15, mavv1 0.05, vox2test 0.05, voxblink2 0.05,
  MAV-Celeb v2 (English-Hindi) 0.15; late phase from 80%: flag 0.3, mavv1 0.15, mavv2 0.15, sa 0.25, savb 0.3.
Member scoring: each member's own config (gender agreement 0.09 and age cue 0.06 on no_gender lists only; values
from earlier training-data CV systems; no test statistics, every pair on its own, no flip).
Training data: FLAG train, VoxCeleb2 dev/test, VoxBlink2 snapshot (32,326 voice rows), MAV-Celeb v1 and v2 train
splits (all declared). Frozen pretrained encoders only. No Bengali speech anywhere.
Fitted numbers: none besides training (plain mean).

| reading | ng_en | ng_bn | g_en | g_bn | mean |
|---|---:|---:|---:|---:|---:|
| eval estimator (primary), not CodaBench | 15.15 | 14.57 | 17.39 | 28.17 | 18.82 |
| eval estimator (t65_70) | 14.80 | 14.57 | 17.31 | 27.97 | 18.66 |
| dev estimator | 13.33 | 13.79 | 21.52 | 21.14 | 17.45 |
| cand_c3_bag eval est / CodaBench | 15.66 | 14.60 | 22.01 | 27.42 | 19.92 / 20.02 |
