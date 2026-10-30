#!/usr/bin/env bash
# tailor_v7 E10 (2026-10-29, PC free, "Continue your experiment"): data never used by p024/p025, re-tested on the
# current recipe (one head p2r1_fn_r100_clip_l12, p024 settings; ref e9_ref 15.94 / 21.50; probe rule).
#   mavv2 (MAV-Celeb v2 English-Hindi, 84 ids; hurt on 2026-10-07 with the old recipe), vox1test (VoxCeleb1 test, 40 ids),
#   Shares added on top (normalised by the trainer); mavv3 stays 0 (tailor_v5 A).
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e10_unused.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "face=[facenet, arcface_r100, clip_vitl14]" "model.loss=siglip")
O="flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1"
OL="flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
echo "$(date '+%F %T') E10 start" >> $L
run() { local n=$1 a=$2; $PY -m tv2.run $C --name $n --set "${S[@]}" "train.shares={$O$a}" "train.late={from: 0.85, shares: {$OL$a}}" >> $L 2>&1; }
run e10_mav2_03 ", mavv2: 0.03"
run e10_mav2_06 ", mavv2: 0.06"
run e10_vox1t_03 ", vox1test: 0.03"
run e10_both_03 ", mavv2: 0.03, vox1test: 0.03"
echo "$(date '+%F %T') E10 DONE" >> $L
