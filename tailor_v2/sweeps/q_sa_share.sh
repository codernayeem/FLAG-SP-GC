#!/usr/bin/env bash
# 2026-10-09: South Asian identities (VoxBlink2 by language folder + VoxCeleb2 dev by LID, 1,063) as their own share.
# Base shares: flag 0.2, mavv1 0.05, mavv3 0.05, vox2dev 0.5, vox2test 0.1, voxblink2 0.1. Runs after q_agecue_fam.
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
while pgrep -f "sweeps/q_agecue_fam" > /dev/null; do sleep 30; done
SNAP="rows_snapshot={voxblink2: {voice: 12686, face: 12714}}"
G="train.id_groups={sa: tailor_data/work/idsets/southasia_all.txt}"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
R="nice -n 5 .venv/bin/python -m tv2.run $C"
$R --name sa_s10 --set "$SNAP" "$G" "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.45, vox2test: 0.1, voxblink2: 0.05, sa: 0.1}"
$R --name sa_s20 --set "$SNAP" "$G" "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.2}"
$R --name sa_s30 --set "$SNAP" "$G" "train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.3, vox2test: 0.05, voxblink2: 0.05, sa: 0.3}"
echo QUEUE DONE
