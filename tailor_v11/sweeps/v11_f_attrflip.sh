#!/usr/bin/env bash
# tailor_v11 step F: mirrored-face MiVOLO / insightface attributes (GPU, after step 0 frees it), then the cue eval (CPU)
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
L=tailor_v11/runs/v11_f_attrflip.out
echo "$(date '+%F %T') v11_f waiting for step 0" >> $L
until grep -qE "v11_s0 DONE|FAILED" tailor_v11/runs/v11_s0_freeze.out; do sleep 60; done
echo "$(date '+%F %T') v11_f start" >> $L
nice -n 10 .venv/bin/python tailor_v11/attr_flip.py extract >> $L 2>&1 || { echo "EXTRACT FAILED" >> $L; exit 1; }
CUDA_VISIBLE_DEVICES="" nice -n 10 .venv/bin/python tailor_v11/attr_flip.py eval >> $L 2>&1 || { echo "EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v11_f DONE" >> $L
