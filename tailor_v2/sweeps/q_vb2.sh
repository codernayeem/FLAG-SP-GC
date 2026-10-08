#!/usr/bin/env bash
# 2026-10-09 queue: phase 6 dry run (dev lists as a new list source, scored by frozen p016), then the p016 members
# retrained on the bigger VoxBlink2 snapshot (CV runs, then all-identity runs) and their families. One GPU job at a time.
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
while pgrep -f "sweeps/ftf_stage2" > /dev/null; do sleep 30; done
PY="nice -n 5 .venv/bin/python"
$PY -m tv2.evallists extract devdry > tailor_data/logs/devdry_extract.log 2>&1 && \
  $PY -m tv2.evallists score devdry p016_fam6_l12_full --out tailor_v2/runs/devdry_p016.zip --compare subs/tailor_v2_fam6_l12_full.zip
SNAP="rows_snapshot={voxblink2: {voice: 12686, face: 12714}}"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_vb2 --set "$SNAP"; done
L=$(for m in $M; do printf "%s_vb2," $m; done); L=${L%,}
$PY -m tv2.family fam6_vb2 --ng $L --g $L
for m in $M; do $PY -m tv2.run tailor_v2/configs/p4fam/$m.yaml --name ${m}_vb2_full --set holdout=false "$SNAP"; done
L=$(for m in $M; do printf "%s_vb2_full," $m; done); L=${L%,}
$PY -m tv2.family fam6_vb2_full --ng $L --g $L
echo QUEUE DONE
