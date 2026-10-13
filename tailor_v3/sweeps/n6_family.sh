#!/usr/bin/env bash
# Night 1, stage 6: p018 recipe + head tau 0.04, dim 128 (stage 5: wins CV and EST in two seed sets).
# Holdout members -> family CV; all-identity members -> family EST (p019 candidate if it beats p018 = 21.71 / CV 16.85).
cd "$(dirname "$0")/../.."
while pgrep -f "probe[.]py tailor_v3/sweeps/n5" > /dev/null; do sleep 30; done
export TV_ROOT=tailor_v3 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
S=("rows_snapshot={voxblink2: {voice: 12686, face: 12714}}" "train.id_groups={sa: tailor_data/work/idsets/southasia_all.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.2}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.5}}" "model.tau=0.04" "model.dim=128")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
PY="nice -n 5 .venv/bin/python"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_t4d128 --set "${S[@]}"; done
L=$(for m in $M; do printf "%s_t4d128," $m; done); L=${L%,}
$PY -m tv2.family fam6_t4d128 --ng $L --g $L
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_t4d128_full --set holdout=false "${S[@]}"; done
L=$(for m in $M; do printf "%s_t4d128_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_t4d128_full --ng $L --g $L
echo QUEUE DONE
