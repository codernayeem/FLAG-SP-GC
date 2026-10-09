#!/usr/bin/env bash
# 2026-10-09: South Asian share design on the best single head (sa_s20 = 17.58 / 22.83): which ids carry the gain.
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
SNAP="rows_snapshot={voxblink2: {voice: 12686, face: 12714}}"
SH="train.shares={flag: 0.2, mavv1: 0.05, mavv3: 0.05, vox2dev: 0.4, vox2test: 0.05, voxblink2: 0.05, sa: 0.2}"
R="nice -n 5 .venv/bin/python -m tv2.run tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml"
$R --name sa20_vb2only --set "$SNAP" "$SH" "train.id_groups={sa: tailor_data/work/idsets/vb2_southasia.txt}"
$R --name sa20_loose --set "$SNAP" "$SH" "train.id_groups={sa: tailor_data/work/idsets/southasia_loose.txt}"
echo QUEUE DONE
