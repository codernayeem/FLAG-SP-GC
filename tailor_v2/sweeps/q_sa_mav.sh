#!/usr/bin/env bash
# 2026-10-09: MAV-Celeb v1 (Urdu) / v2 (Hindi) identities inside the South Asian share group (single head; sa_s20 = 17.58 / 22.83).
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
SNAP="rows_snapshot={voxblink2: {voice: 12686, face: 12714}}"
R="nice -n 5 .venv/bin/python -m tv2.run tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml"
$R --name sa25_mav12 --set "$SNAP" "train.id_groups={sa: tailor_data/work/idsets/sa_mav12.txt}" "train.shares={flag: 0.2, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.25}"
$R --name sa20_mav2 --set "$SNAP" "train.id_groups={sa: tailor_data/work/idsets/sa_mav2.txt}" "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.2}"
echo QUEUE DONE
