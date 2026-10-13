#!/usr/bin/env bash
# 2026-10-09: South Asian share 0.2 (best of 0.1/0.2/0.3 on CV and EST) in all four fam6 members: holdout (CV) and
# all-identity (EST, candidate) families.
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
SNAP="rows_snapshot={voxblink2: {voice: 12686, face: 12714}}"
G="train.id_groups={sa: tailor_data/work/idsets/southasia_all.txt}"
SH="train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.2}"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
PY="nice -n 5 .venv/bin/python"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_sa20 --set "$SNAP" "$G" "$SH"; done
L=$(for m in $M; do printf "%s_sa20," $m; done); L=${L%,}
$PY -m tv2.family fam6_sa20 --ng $L --g $L
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_sa20_full --set holdout=false "$SNAP" "$G" "$SH"; done
L=$(for m in $M; do printf "%s_sa20_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_sa20_full --ng $L --g $L
echo QUEUE DONE
