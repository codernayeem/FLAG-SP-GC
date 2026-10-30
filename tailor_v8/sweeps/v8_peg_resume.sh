#!/usr/bin/env bash
# tailor_v8 E2 resume (2026-10-30, USER: "DO the remaining first"): the chain stopped at the WSL restart (C: full) after
# the g_pelg holdout members. Same settings as v8_peg.sh: the 4 g_pelg full members, the symlinks, the 8 families.
cd "$(dirname "$0")/../.."
L=tailor_v8/runs/v8_peg.out
echo "$(date '+%F %T') E2 resume" >> $L
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip")
F="facenet, arcface_r100, clip_vitl14"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
T=g_pelg; A="pe_core_l14, pe_core_g14"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}" "face=[${FACE[$m]}, $A]" >> $L 2>&1; done
for d in tailor_v7/runs/*_p2r1_*_g_peg tailor_v7/runs/*_p2r1_*_g_peg_full tailor_v7/runs/*_p2r1_*_g_pelg tailor_v7/runs/*_p2r1_*_g_pelg_full; do
  ln -sfn "$PWD/$d" tailor_v7/x8/runs/
done
echo "$(date '+%F %T') E2 members done" >> $L

lst() {  # suffix ("" or _full), then tags
  local s=$1; shift; local h="" m t
  for m in $M; do for t in "$@"; do h+="${m}_$t$s,"; done; done
  echo ${h%,}
}
for s in "" _full; do
  for f in "fam8_peg:e_s2 g_peg" "fam8_lg:g_pe g_peg" "fam12_peg:e_s2 g_pe g_peg" "fam8_pelg:e_s2 g_pelg"; do
    n=${f%%:*}; t=${f#*:}
    TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n$s --ng $(lst "$s" $t) --g $(lst "$s" $t) >> $L 2>&1
  done
done
echo "$(date '+%F %T') E2 DONE" >> $L
