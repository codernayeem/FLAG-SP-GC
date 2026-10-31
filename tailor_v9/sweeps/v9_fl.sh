#!/usr/bin/env bash
# tailor_v9 step 2 (2026-10-30, USER: "Try it"): FLAG-like external identities as their own sampling group `fl`
# (tailor_v9/flaglike.py: top 2,000 by a FLAG-vs-external classifier on training rows; 1,936 VoxBlink2, 1,866 of them
# in savb). `fl` is listed last in id_groups, so it takes its identities out of savb / sa. Fixed in advance:
#   A  main savb .05 fl .05;            late savb .125 fl .125         (fl split out of savb, same total)
#   B  main vox2dev .3 fl .1;           late sa .15 savb .15 fl .2     (fl added on top)
#   C  main savb .05 fl .05;            late sa .1 savb .1 fl .3       (fl heavy in the late phase)
#   R  = B with the random control group (v9_random2000: same source mix)
# 4 p024 member configs each (holdout, s2, SigLIP); families vs fam6_e_s2 (holdout CV 15.64 / estimator 21.43).
# Log tailor_v9/runs/v9_fl.out.
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_fl.out
export TV_ROOT=tailor_v9 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
B=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "model.loss=siglip")
declare -A FACE=([p2r1_fn_r100_clip_l12]="facenet, arcface_r100, clip_vitl14"
                 [p2r1_fn_r100_fc7_clip_l12]="facenet, arcface_r100, vggface_fc7, clip_vitl14"
                 [p2r1_mlp_l12]="facenet, vggface_fc7, clip_vitl14"
                 [p2r1_fn_farl_cliph_l12]="facenet, farl_b16, clip_vith14")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
declare -A MAIN=([A]="flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.05, fl: 0.05"
                 [B]="flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.3, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1, fl: 0.1"
                 [C]="flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.05, fl: 0.05")
declare -A LATE=([A]="flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.125, fl: 0.125"
                 [B]="flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.15, savb: 0.15, fl: 0.2"
                 [C]="flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.1, savb: 0.1, fl: 0.3")
echo "$(date '+%F %T') v9 fl start" >> $L
for V in A B C R; do
  K=$V; F=$I/v9_flaglike_top2000.txt
  [ $V = R ] && { K=B; F=$I/v9_random2000.txt; }
  for m in $M; do
    $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_fl$V --set "${B[@]}" "face=[${FACE[$m]}]" \
      "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt, fl: $F}" \
      "train.shares={${MAIN[$K]}}" "train.late={from: 0.85, shares: {${LATE[$K]}}}" >> $L 2>&1
  done
  h=$(for m in $M; do printf "%s_fl$V," $m; done); h=${h%,}
  $PY -m tv2.family fam4_fl$V --ng $h --g $h >> $L 2>&1
  echo "$(date '+%F %T') fl$V done" >> $L
done
echo "$(date '+%F %T') v9 fl DONE" >> $L
