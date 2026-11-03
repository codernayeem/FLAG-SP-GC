#!/usr/bin/env bash
# tailor_v10 step 5: freeze the CV-selected confidence-weighted age cue on p027's 24 full members (CPU only), score
# dev from the frozen files, new dev estimator. Must reproduce agecon.py's SELECTED full 16.704 (estimator, not CodaBench).
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_agecon_freeze.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
echo "$(date '+%F %T') freeze start" >> $L
$PY -m tv2.system freeze cand_fam12_g09_s6_agecon --ng "p2r1_fn_r100_clip_l12_e_s2_full,p2r1_fn_r100_fc7_clip_l12_e_s2_full,p2r1_mlp_l12_e_s2_full,p2r1_fn_farl_cliph_l12_e_s2_full,p2r1_fn_r100_clip_l12_g_peg_full,p2r1_fn_r100_fc7_clip_l12_g_peg_full,p2r1_mlp_l12_g_peg_full,p2r1_fn_farl_cliph_l12_g_peg_full,p2r1_fn_r100_clip_l12_g_pemc_full,p2r1_fn_r100_fc7_clip_l12_g_pemc_full,p2r1_mlp_l12_g_pemc_full,p2r1_fn_farl_cliph_l12_g_pemc_full,p2r1_fn_r100_clip_l12_e_s2_s345_full,p2r1_fn_r100_fc7_clip_l12_e_s2_s345_full,p2r1_mlp_l12_e_s2_s345_full,p2r1_fn_farl_cliph_l12_e_s2_s345_full,p2r1_fn_r100_clip_l12_g_peg_s345_full,p2r1_fn_r100_fc7_clip_l12_g_peg_s345_full,p2r1_mlp_l12_g_peg_s345_full,p2r1_fn_farl_cliph_l12_g_peg_s345_full,p2r1_fn_r100_clip_l12_g_pemc_s345_full,p2r1_fn_r100_fc7_clip_l12_g_pemc_s345_full,p2r1_mlp_l12_g_pemc_s345_full,p2r1_fn_farl_cliph_l12_g_pemc_s345_full" --g "p2r1_fn_r100_clip_l12_e_s2_full,p2r1_fn_r100_fc7_clip_l12_e_s2_full,p2r1_mlp_l12_e_s2_full,p2r1_fn_farl_cliph_l12_e_s2_full,p2r1_fn_r100_clip_l12_g_peg_full,p2r1_fn_r100_fc7_clip_l12_g_peg_full,p2r1_mlp_l12_g_peg_full,p2r1_fn_farl_cliph_l12_g_peg_full,p2r1_fn_r100_clip_l12_g_pemc_full,p2r1_fn_r100_fc7_clip_l12_g_pemc_full,p2r1_mlp_l12_g_pemc_full,p2r1_fn_farl_cliph_l12_g_pemc_full,p2r1_fn_r100_clip_l12_e_s2_s345_full,p2r1_fn_r100_fc7_clip_l12_e_s2_s345_full,p2r1_mlp_l12_e_s2_s345_full,p2r1_fn_farl_cliph_l12_e_s2_s345_full,p2r1_fn_r100_clip_l12_g_peg_s345_full,p2r1_fn_r100_fc7_clip_l12_g_peg_s345_full,p2r1_mlp_l12_g_peg_s345_full,p2r1_fn_farl_cliph_l12_g_peg_s345_full,p2r1_fn_r100_clip_l12_g_pemc_s345_full,p2r1_fn_r100_fc7_clip_l12_g_pemc_s345_full,p2r1_mlp_l12_g_pemc_s345_full,p2r1_fn_farl_cliph_l12_g_pemc_s345_full" --snapshot voxblink2:voice=32326,face=32569 \
  --score-override "{gender_agree: {w: 0.09}, age_agree: {w: {no_gender: 0.06, gender: 0.075}, conf: {s0: 8}}}" \
  --note "tailor_v10 step 5: p027 + confidence-weighted age cue (voice-age spread, s0 8), gender-track age weight 0.075" >> $L 2>&1 || exit 1
$PY - >> $L 2>&1 <<'PYEOF'
from tv1 import data as D, estimate as E
from tv2.system import score
pairs = D.dev_pairs()
res = score("cand_fam12_g09_s6_agecon", pairs)
E.write_dev_zip(res.sim, pairs, D.REPO / "subs" / "tailor_v10_fam12_g09_s6_agecon_full.zip")
print("zip written")
PYEOF
.venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/tailor_v10_fam12_g09_s6_agecon_full.zip >> $L 2>&1
echo "$(date '+%F %T') freeze DONE" >> $L
