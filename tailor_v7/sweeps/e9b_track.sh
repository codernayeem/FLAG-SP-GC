#!/usr/bin/env bash
# tailor_v7 E9b (2026-10-29, USER: "Pc is free until i explicitly say. Continue your experiment").
# E9: a larger real FLAG share helps the gender lists and hurts no_gender, monotonically, on the estimator and on the
# CV FLAG cells. E9b: per-track system (the track may switch the model; compliant):
#   0) probes (one head, info only): FLAG 0.45 / 0.6 and 0.6 / 0.8 with replacement (does the gender gain continue?)
#   1) the 8 p025 members retrained with the e9_rep30 sampling (replacement, FLAG 0.30 main / 0.45 late), holdout + full:
#      tags g9 (own faces) and g9pe (+ pe_core_l14)
#   2) fixed in advance, two families: fam8_trk28 (ng = p025 members, g = the 8 g9/g9pe members),
#      fam16_trk28b (ng = p025 members, g = p025 + g9/g9pe members, 16)
# Rule vs p025 (holdout 15.44 / full estimator 20.80; CV FLAG g 17.77, ng 11.49): estimator better by > 0.35 and
# CV FLAG gender cell not worse (overall CV is expected worse: MAV/Vox cells). Log tailor_v7/runs/e9b_track.out.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e9b_track.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
O="mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1"
OL="mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25"
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip" train.replace=true)
R30=("train.shares={flag: 0.3, $O}" "train.late={from: 0.85, shares: {flag: 0.45, $OL}}")
echo "$(date '+%F %T') E9b start" >> $L

C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
F="face=[facenet, arcface_r100, clip_vitl14]"
$PY -m tv2.run $C --name e9_rep45 --set "${S[@]}" "$F" "train.shares={flag: 0.45, $O}" "train.late={from: 0.85, shares: {flag: 0.6, $OL}}" >> $L 2>&1
$PY -m tv2.run $C --name e9_rep60 --set "${S[@]}" "$F" "train.shares={flag: 0.6, $O}" "train.late={from: 0.85, shares: {flag: 0.8, $OL}}" >> $L 2>&1
echo "$(date '+%F %T') E9b probes done" >> $L

declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for T in g9 g9pe; do
  A=""; [ $T = g9pe ] && A=", pe_core_l14"
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}" "${R30[@]}" "face=[${FACE[$m]}$A]" >> $L 2>&1; done
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}" "${R30[@]}" "face=[${FACE[$m]}$A]" >> $L 2>&1; done
done
for d in tailor_v7/runs/*_p2r1_*_g9 tailor_v7/runs/*_p2r1_*_g9_full tailor_v7/runs/*_p2r1_*_g9pe tailor_v7/runs/*_p2r1_*_g9pe_full; do
  ln -sfn "$PWD/$d" tailor_v7/x8/runs/
done
echo "$(date '+%F %T') E9b members done" >> $L

lst() {  # suffix ("" or _full), then tags
  local s=$1; shift; local h="" m t
  for m in $M; do for t in "$@"; do h+="${m}_$t$s,"; done; done
  echo ${h%,}
}
for s in "" _full; do
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family fam8_trk28$s --ng $(lst "$s" e_s2 g_pe) --g $(lst "$s" g9 g9pe) >> $L 2>&1
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family fam16_trk28b$s --ng $(lst "$s" e_s2 g_pe) --g $(lst "$s" e_s2 g_pe g9 g9pe) >> $L 2>&1
done
echo "$(date '+%F %T') E9b DONE" >> $L
