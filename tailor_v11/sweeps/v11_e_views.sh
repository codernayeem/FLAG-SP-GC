#!/usr/bin/env bash
# tailor_v11 step E: 4 fixed face views (orig, flip, centre zoom 90%, its mirror); GPU extract after step F, then CPU
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
L=tailor_v11/runs/v11_e_views.out
echo "$(date '+%F %T') v11_e waiting for step F" >> $L
until grep -qE "v11_f DONE|FAILED" tailor_v11/runs/v11_f_attrflip.out 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') v11_e start" >> $L
nice -n 10 .venv/bin/python tailor_v11/views.py extract >> $L 2>&1 || { echo "EXTRACT FAILED" >> $L; exit 1; }
export CUDA_VISIBLE_DEVICES=""
nice -n 10 .venv/bin/python tailor_v11/views.py score >> $L 2>&1 || { echo "SCORE FAILED" >> $L; exit 1; }
nice -n 10 .venv/bin/python tailor_v11/views.py eval >> $L 2>&1 || { echo "EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v11_e DONE" >> $L
