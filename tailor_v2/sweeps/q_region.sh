#!/usr/bin/env bash
# 2026-10-09: does the language region of the extra identities matter? VoxBlink2 limited to its 608 South Asian
# speakers vs 608 random others (same head, same snapshot, 3 seeds). Runs after q_vb2.
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
while pgrep -f "sweeps/q_vb2" > /dev/null; do sleep 30; done
PY="nice -n 5 .venv/bin/python"
SNAP="rows_snapshot={voxblink2: {voice: 12686, face: 12714}}"
C=tailor_v2/configs/p4fam/p2r1_fn_r100_clip_l12.yaml
$PY -m tv2.run $C --name reg_vb2_sa --set "$SNAP" "train.keep_ids={voxblink2: tailor_data/work/idsets/vb2_southasia.txt}"
$PY -m tv2.run $C --name reg_vb2_rand --set "$SNAP" "train.keep_ids={voxblink2: tailor_data/work/idsets/vb2_rand_nonsa.txt}"
echo QUEUE DONE
