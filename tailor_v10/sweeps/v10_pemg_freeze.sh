#!/usr/bin/env bash
# tailor_v10 step 4d (2026-11-03): freeze fam12_pemg_s6 = p027 with every MetaCLIP2-H member replaced by its MetaCLIP2-G
# twin (24 full members, 6 seeds), p027 scoring (gender_agree.w 0.09). CPU only. Must reproduce the family's NEW dev
# estimator full 16.60 (estimator, not CodaBench). The agecon override is NOT stacked: on this family it ties on the
# new estimator full (16.61 vs 16.60; CV 14.98 vs 15.09; tailor_v10/runs/agecon_pemg.csv).
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_pemg_freeze.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
echo "$(date '+%F %T') freeze start" >> $L
$PY -m tv2.system freeze cand_fam12_pemg_s6 --ng "p2r1_fn_r100_clip_l12_e_s2_full,p2r1_fn_r100_fc7_clip_l12_e_s2_full,p2r1_mlp_l12_e_s2_full,p2r1_fn_farl_cliph_l12_e_s2_full,p2r1_fn_r100_clip_l12_g_peg_full,p2r1_fn_r100_fc7_clip_l12_g_peg_full,p2r1_mlp_l12_g_peg_full,p2r1_fn_farl_cliph_l12_g_peg_full,p2r1_fn_r100_clip_l12_g_pemg_full,p2r1_fn_r100_fc7_clip_l12_g_pemg_full,p2r1_mlp_l12_g_pemg_full,p2r1_fn_farl_cliph_l12_g_pemg_full,p2r1_fn_r100_clip_l12_e_s2_s345_full,p2r1_fn_r100_fc7_clip_l12_e_s2_s345_full,p2r1_mlp_l12_e_s2_s345_full,p2r1_fn_farl_cliph_l12_e_s2_s345_full,p2r1_fn_r100_clip_l12_g_peg_s345_full,p2r1_fn_r100_fc7_clip_l12_g_peg_s345_full,p2r1_mlp_l12_g_peg_s345_full,p2r1_fn_farl_cliph_l12_g_peg_s345_full,p2r1_fn_r100_clip_l12_g_pemg_s345_full,p2r1_fn_r100_fc7_clip_l12_g_pemg_s345_full,p2r1_mlp_l12_g_pemg_s345_full,p2r1_fn_farl_cliph_l12_g_pemg_s345_full" --g "p2r1_fn_r100_clip_l12_e_s2_full,p2r1_fn_r100_fc7_clip_l12_e_s2_full,p2r1_mlp_l12_e_s2_full,p2r1_fn_farl_cliph_l12_e_s2_full,p2r1_fn_r100_clip_l12_g_peg_full,p2r1_fn_r100_fc7_clip_l12_g_peg_full,p2r1_mlp_l12_g_peg_full,p2r1_fn_farl_cliph_l12_g_peg_full,p2r1_fn_r100_clip_l12_g_pemg_full,p2r1_fn_r100_fc7_clip_l12_g_pemg_full,p2r1_mlp_l12_g_pemg_full,p2r1_fn_farl_cliph_l12_g_pemg_full,p2r1_fn_r100_clip_l12_e_s2_s345_full,p2r1_fn_r100_fc7_clip_l12_e_s2_s345_full,p2r1_mlp_l12_e_s2_s345_full,p2r1_fn_farl_cliph_l12_e_s2_s345_full,p2r1_fn_r100_clip_l12_g_peg_s345_full,p2r1_fn_r100_fc7_clip_l12_g_peg_s345_full,p2r1_mlp_l12_g_peg_s345_full,p2r1_fn_farl_cliph_l12_g_peg_s345_full,p2r1_fn_r100_clip_l12_g_pemg_s345_full,p2r1_fn_r100_fc7_clip_l12_g_pemg_s345_full,p2r1_mlp_l12_g_pemg_s345_full,p2r1_fn_farl_cliph_l12_g_pemg_s345_full" --snapshot voxblink2:voice=32326,face=32569 \
  --score-override "{gender_agree: {w: 0.09}}" \
  --note "tailor_v10 step 4: p027 with MetaCLIP2-G (metaclip2_g14, pass fgen5) members in place of MetaCLIP2-H" >> $L 2>&1 || exit 1
$PY -m tv2.system verify cand_fam12_pemg_s6 --zip tailor_v7/x8/runs/20261102T193514Z_fam12_pemg_s6_full/fam12_pemg_s6_full.zip >> $L 2>&1 || { echo "VERIFY FAILED" >> $L; exit 1; }
$PY - >> $L 2>&1 <<'PYEOF'
from tv1 import data as D, estimate as E
from tv2.system import score
pairs = D.dev_pairs()
res = score("cand_fam12_pemg_s6", pairs)
E.write_dev_zip(res.sim, pairs, D.REPO / "subs" / "tailor_v10_fam12_pemg_s6_full.zip")
print("zip written")
PYEOF
.venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/tailor_v10_fam12_pemg_s6_full.zip >> $L 2>&1
echo "$(date '+%F %T') freeze DONE" >> $L
