#!/usr/bin/env bash
# 2026-10-09: learned voice age (w 0.06) on the whole bigger-data family: holdout members (CV) and full members (EST).
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for s in vb2 vb2_full; do
  for m in $M; do nice -n 5 .venv/bin/python -m tv2.rescore ${m}_$s ${m}_${s}_ar --set score.age_agree.voice=ridge; done
  L=$(for m in $M; do printf "%s_%s_ar," $m $s; done); L=${L%,}
  nice -n 5 .venv/bin/python -m tv2.family fam6_${s}_ar --ng $L --g $L
done
echo QUEUE DONE
