#!/usr/bin/env bash
# tailor_v7 E11 (2026-10-29, USER: "Go"): one head p2r1_fn_r100_clip_l12, p024 settings, vs e9_ref 15.94 / 21.50 (probe rule).
#   same_video p: for a fraction p of batch identities the voice row comes from the same video as the face row
#     (train.same_video, external sources only; FLAG has no video ids). Training always paired across videos so far.
#   ema d: evaluate the weight EMA (tailor_v5 D d_ema was a tie on the p022 recipe; retest with SigLIP + p024 mix).
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e11_video_ema.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "face=[facenet, arcface_r100, clip_vitl14]" "model.loss=siglip")
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
echo "$(date '+%F %T') E11 start" >> $L
run() { local n=$1; shift; $PY -m tv2.run $C --name $n --set "${S[@]}" "$@" >> $L 2>&1; }
run e11_sv25 train.same_video=0.25
run e11_sv50 train.same_video=0.5
run e11_sv100 train.same_video=1.0
run e11_ema999 train.ema=0.999
run e11_ema9995 train.ema=0.9995
echo "$(date '+%F %T') E11 DONE" >> $L
