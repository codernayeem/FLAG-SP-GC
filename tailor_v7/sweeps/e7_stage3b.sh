#!/usr/bin/env bash
# tailor_v7 E7 stage 3b (2026-10-28, USER: "DO 1"): follow-up to the one ReDimNet2 swap that passed the probe rule.
# wespeaker_r34 -> redimnet2_b6 in every p024 member's voice set, with and without the PE-Core L face twin.
#   b) families g_r2s (own faces) and g_pe_r2s (faces + pe_core_l14), holdout + full; rule vs p024 15.64 / 21.00
#   c) mixes (fixed in advance, only these two): fam8_r2s_pe_mix = g_r2s + g_pe_r2s (= p025 with r34 -> B6),
#      fam8_r2s_gpe_mix = g_r2s + g_pe (twins differ in voice set too); rule vs p025 15.44 / 20.80
# One GPU process. Log tailor_v7/runs/e7_stage3b.out.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e7_stage3b.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, redimnet2_b6, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip")
declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') E7 stage 3b start" >> $L

fam() {  # tag, extra face encoders ("" for none)
  local T=$1 A=$2 m h
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}" "face=[${FACE[$m]}$A]" >> $L 2>&1; done
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}$A]" >> $L 2>&1; done
  h=$(for m in $M; do printf "%s_$T," $m; done); $PY -m tv2.family fam6_$T --ng ${h%,} --g ${h%,} >> $L 2>&1
  h=$(for m in $M; do printf "%s_${T}_full," $m; done); $PY -m tv2.family fam6_${T}_full --ng ${h%,} --g ${h%,} >> $L 2>&1
  for d in tailor_v7/runs/*_p2r1_*_$T tailor_v7/runs/*_p2r1_*_${T}_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
  echo "$(date '+%F %T') E7 family $T done" >> $L
}
fam g_r2s ""
fam g_pe_r2s ", pe_core_l14"

mix() {  # name, then member tags
  local n=$1; shift; local h="" f=""
  for m in $M; do for t in "$@"; do h+="${m}_$t,"; f+="${m}_${t}_full,"; done; done
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n --ng ${h%,} --g ${h%,} >> $L 2>&1
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family ${n}_full --ng ${f%,} --g ${f%,} >> $L 2>&1
}
mix fam8_r2s_pe_mix g_r2s g_pe_r2s
mix fam8_r2s_gpe_mix g_r2s g_pe
echo "$(date '+%F %T') E7 STAGE3B DONE" >> $L
