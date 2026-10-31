#!/usr/bin/env bash
# tailor_v9 step 5 (2026-10-31): p026 members rescored with gender_agree.w 0.09 (no_gender lists; was 0.03), the one cue
# change that improves holdout CV and the new estimator (tailor_v9/cues.py, ages.py); then the family fam8_peg_g09.
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_g09.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') v9_g09 start" >> $L
ng=""; ngf=""
for t in e_s2 g_peg; do for m in $M; do for s in "" _full; do
  $PY -m tv2.rescore ${m}_$t$s ${m}_${t}_g09$s --set score.gender_agree.w=0.09 >> $L 2>&1
done; ng+="${m}_${t}_g09,"; ngf+="${m}_${t}_g09_full,"; done; done
$PY -m tv2.family fam8_peg_g09 --ng "${ng%,}" --g "${ng%,}" >> $L 2>&1
$PY -m tv2.family fam8_peg_g09_full --ng "${ngf%,}" --g "${ngf%,}" >> $L 2>&1
echo "$(date '+%F %T') v9_g09 DONE" >> $L
