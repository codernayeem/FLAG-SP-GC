#!/usr/bin/env bash
# tailor_v7 E6 step 1: probes for the new encoders, same recipe as tailor_v6/sweeps/e4_probe.sh (p024 member config,
# SigLIP, snapshot s2, holdout, seeds 0-2). face: each new face encoder alone (voices = p024 five) and added to the
# ref face set; voice: ReDimNet alone (faces = ref) and added to the p024 voice set. Then the matched-negative table.
# Comparison rows (tailor_v6 E4): ref 15.94 / matched 27.96; FaRL alone 18.18 / 28.23; vb2_samr100 alone 17.15 / 28.08.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/e6_probes.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v6 PYTHONUNBUFFERED=1
I=tailor_data/work/idsets
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "model.loss=siglip")
V="wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft"
F="facenet, arcface_r100, clip_vitl14"
PY="nice -n 5 .venv/bin/python"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
names=()
if [ "$1" = face ]; then
  for f in pe_core_l14 dfn5b_vith14 metaclip2_vith14; do
    $PY -m tv2.run $C --name e6_f_$f --set "${S[@]}" "face=[$f]" "voice=[$V]" >> $L 2>&1
    $PY -m tv2.run $C --name e6_fadd_$f --set "${S[@]}" "face=[$F, $f]" "voice=[$V]" >> $L 2>&1
    names+=(e6_f_$f e6_fadd_$f)
  done
else
  $PY -m tv2.run $C --name e6_v_redimnet_m --set "${S[@]}" "face=[$F]" "voice=[redimnet_m]" >> $L 2>&1
  $PY -m tv2.run $C --name e6_vadd_redimnet_m --set "${S[@]}" "face=[$F]" "voice=[$V, redimnet_m]" >> $L 2>&1
  names+=(e6_v_redimnet_m e6_vadd_redimnet_m)
fi
E4_OUT=tailor_v7/analysis/e6_matched.md TV_ROOT=tailor_v7 $PY tailor_v6/e4_matched.py e4_ref "${names[@]}" >> $L 2>&1
echo "E6_PROBES $1 DONE" >> $L
