#!/usr/bin/env bash
# Night 1, stage 3: p017 family + two-phase end mix (last 15% of steps: sa 0.5, flag 0.3), seeds 0-2 as p017.
# Holdout members -> family CV; all-identity members -> family EST (p018 candidate if it beats p017 = 22.24).
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v3 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
S=("rows_snapshot={voxblink2: {voice: 12686, face: 12714}}" "train.id_groups={sa: tailor_data/work/idsets/southasia_all.txt}"
   "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.2}"
   "train.late={from: 0.85, shares: {flag: 0.3, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.05, vox2test: 0.025, voxblink2: 0.025, sa: 0.5}}")
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
PY="nice -n 5 .venv/bin/python"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_l85 --set "${S[@]}"; done
L=$(for m in $M; do printf "%s_l85," $m; done); L=${L%,}
$PY -m tv2.family fam6_l85 --ng $L --g $L
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_l85_full --set holdout=false "${S[@]}"; done
L=$(for m in $M; do printf "%s_l85_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_l85_full --ng $L --g $L
echo QUEUE DONE
