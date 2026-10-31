#!/usr/bin/env bash
# tailor_v9 step 1 (2026-10-30, USER: "GO (pc is for us for 2 day)"): training-data filters on ONE head, fixed in advance
# (tailor_v9/filters.py, from the audit tailor_v9/runs/audit.out). Head = ref + PE-Core L (tailor_v7 E6 e6_fadd_pe_core_l14:
# CV 15.62 / estimator 21.18), p024 member recipe, SigLIP, snapshot s2, holdout, seeds 0-2. v9_ref reruns it.
# Probe rule vs v9_ref: CV >= 0.2 better and estimator not worse by > 0.35; a filter must also beat its random control
# (S1/V1 vs RV, F1 vs RF, G vs RID). Log tailor_v9/runs/v9_probes.out.
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_probes.out
export TV_ROOT=tailor_v9 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
I=tailor_data/work/idsets
W=tailor_data/work/v9
S=("rows_snapshot={voxblink2: {voice: 32326, face: 32569}}"
   "train.id_groups={sa: $I/vox2dev_southasia.txt, savb: $I/vb2_southasia_s2.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}"
   "voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft]"
   "face=[facenet, arcface_r100, clip_vitl14, pe_core_l14]"
   "model.loss=siglip")
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
echo "$(date '+%F %T') v9 probes start" >> $L
$PY -m tv2.run $C --name v9_ref --set "${S[@]}" >> $L 2>&1
for f in G S1 V1 F1 RV RF RID S2 V2 F2 CV CF FVS ALL; do
  $PY -m tv2.run $C --name v9_$f --set "${S[@]}" "train.drop=$W/drop_$f.parquet" >> $L 2>&1
done
echo "$(date '+%F %T') v9 probes DONE" >> $L
