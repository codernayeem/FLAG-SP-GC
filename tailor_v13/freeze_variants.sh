#!/usr/bin/env bash
# tailor_v13 step 4: freeze the tailor_v12 near-miss compositions as local candidate systems (p032 scoring: gender
# 0.09 on no_gender, age-cue confidence s0 8, face flip; p032 training snapshot), CPU. Analysis only.
cd "$(dirname "$0")/.."
L=tailor_v13/runs/freeze_variants.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
K="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
MK="p2r1_mlpr100_l12 p2r1_mlpfc7r_l12 p2r1_mlpfarl_l12"
list() { local out=""; for t in $2; do for m in $1; do out+="${m}_${t}_full,"; done; done; echo "${out%,}"; }
declare -A SYS
SYS[cand_v13_p032half]=$(list "$K" "g_peg g_pemg")
SYS[cand_v13_nor34]=$(list "$K" "g_peg_s0_nor34 g_pemg_nor34 g_peg_s345_nor34 g_pemg_s345_nor34")
SYS[cand_v13_mlpk]="$(list "$K" "g_peg g_pemg g_peg_s345 g_pemg_s345"),$(list "$MK" "g_peg_s0 g_pemg g_peg_s345 g_pemg_s345")"
SYS[cand_v13_emo6]=$(list "$K" "g_peg_s0_emo6 g_pemg_emo6")
SYS[cand_v13_al618]=$(list "$K" "g_peg_s0_al618 g_pemg_al618")
for NAME in cand_v13_p032half cand_v13_mlpk cand_v13_emo6 cand_v13_al618; do
  [ -d tailor_data/systems/$NAME ] && { echo "skip $NAME" >> $L; continue; }
  echo "$(date '+%F %T') freeze $NAME: ${SYS[$NAME]}" >> $L
  $PY -m tv2.system freeze $NAME --ng "${SYS[$NAME]}" --g "${SYS[$NAME]}" --snapshot voxblink2:voice=32326,face=32569 \
    --score-override "{gender_agree: {w: 0.09}, age_agree: {conf: {s0: 8}}}" --face-flip \
    --note "tailor_v13 analysis candidate (tailor_v12 composition variant, p032 scoring)" >> $L 2>&1 || { echo "FREEZE FAILED $NAME" >> $L; exit 1; }
  chmod -R a-w tailor_data/systems/$NAME
done
echo "$(date '+%F %T') ALLDONE" >> $L
