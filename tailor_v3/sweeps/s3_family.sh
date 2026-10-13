#!/usr/bin/env bash
# Stage 3c: p018 recipe on VoxBlink2 snapshot s1 with split South Asian groups 50/50 (s2_split50: probe CV -0.35,
# EST -0.29 vs n5_ref_l85, same seeds). Holdout members -> family CV; all-identity members -> family EST
# (p019 candidate if it beats p018 = EST 21.71 / CV 16.85).
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v3 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
S=("rows_snapshot={voxblink2: {voice: 15971, face: 16014}}"
   "train.id_groups={sa: tailor_data/work/idsets/vox2dev_southasia.txt, savb: tailor_data/work/idsets/vb2_southasia_s1.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.1, savb: 0.1}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.25, savb: 0.25}}")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
PY="nice -n 5 .venv/bin/python"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_s1sp50 --set "${S[@]}"; done
L=$(for m in $M; do printf "%s_s1sp50," $m; done); L=${L%,}
$PY -m tv2.family fam6_s1sp50 --ng $L --g $L
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_s1sp50_full --set holdout=false "${S[@]}"; done
L=$(for m in $M; do printf "%s_s1sp50_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_s1sp50_full --ng $L --g $L
echo QUEUE DONE
