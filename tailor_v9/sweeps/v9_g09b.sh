#!/usr/bin/env bash
# tailor_v9 step 5b: g_pemc members rescored with gender_agree.w 0.09, then fam12_peg_pemc_g09 (e_s2 + g_peg + g_pemc).
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_g09.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for m in $M; do for s in "" _full; do $PY -m tv2.rescore ${m}_g_pemc$s ${m}_g_pemc_g09$s --set score.gender_agree.w=0.09 >> $L 2>&1; done; done
for s in "" _full; do
  l=""; for t in e_s2 g_peg g_pemc; do for m in $M; do l+="${m}_${t}_g09$s,"; done; done
  $PY -m tv2.family fam12_peg_pemc_g09$s --ng "${l%,}" --g "${l%,}" >> $L 2>&1
done
echo "$(date '+%F %T') v9_g09b DONE" >> $L
