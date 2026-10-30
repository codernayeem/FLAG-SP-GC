#!/usr/bin/env bash
# tailor_v8 (2026-10-29): same-segment face/voice pairing, probes then the 8 p025 members. Plan: tailor_v8/NOTES.md.
cd "$(dirname "$0")/../.."
L=tailor_v8/runs/v8_seg.out
export TV_ROOT=tailor_v8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip" train.pair_level=segment)
echo "$(date '+%F %T') v8 start" >> $L

C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
F="face=[facenet, arcface_r100, clip_vitl14]"
$PY -m tv2.run $C --name v8_seg100 --set "${S[@]}" "$F" train.same_video=1.0 >> $L 2>&1
$PY -m tv2.run $C --name v8_seg50 --set "${S[@]}" "$F" train.same_video=0.5 >> $L 2>&1
$PY -m tv2.run $C --name v8_seg100_flag --set "${S[@]}" "$F" train.same_video=1.0 "train.pair_groups=[flag]" >> $L 2>&1
echo "$(date '+%F %T') v8 probes done" >> $L

declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for T in s8 s8pe; do
  A=""; [ $T = s8pe ] && A=", pe_core_l14"
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_$T --set "${S[@]}" train.same_video=1.0 "face=[${FACE[$m]}$A]" >> $L 2>&1; done
  for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_${T}_full --set holdout=false "${S[@]}" train.same_video=1.0 "face=[${FACE[$m]}$A]" >> $L 2>&1; done
done
echo "$(date '+%F %T') v8 members done" >> $L
lst() { local s=$1 h="" m t; for m in $M; do for t in s8 s8pe; do h+="${m}_$t$s,"; done; done; echo ${h%,}; }
$PY -m tv2.family fam8_seg --ng $(lst "") --g $(lst "") >> $L 2>&1
$PY -m tv2.family fam8_seg_full --ng $(lst _full) --g $(lst _full) >> $L 2>&1
echo "$(date '+%F %T') v8 DONE" >> $L
