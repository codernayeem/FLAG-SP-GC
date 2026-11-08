#!/usr/bin/env bash
# tailor_v11 step A: p031 + p028's confidence-weighted age cue, settings unchanged (CPU, no training)
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
L=tailor_v11/runs/v11_a_agecon.out
echo "$(date '+%F %T') v11_a start" >> $L
nice -n 10 .venv/bin/python tailor_v11/agecon_flip.py >> $L 2>&1 || echo "FAILED" >> $L
echo "$(date '+%F %T') v11_a DONE" >> $L
