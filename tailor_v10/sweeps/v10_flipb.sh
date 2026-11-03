#!/usr/bin/env bash
# tailor_v10 step 8 (2026-11-03, USER "Do 1"): flipped metaclip2_g14 faces, then flip-averaged rescoring of the p029
# pool (tailor_v10/NOTES.md "Step 8"). Resumable. Log tailor_v10/runs/v10_flipb.out
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_flipb.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
echo "$(date '+%F %T') v10_flipb start" >> $L
nice -n 10 .venv/bin/python tailor_v10/flip_extract.py >> $L 2>&1 || { echo "$(date '+%F %T') v10_flipb STOPPED (extract)" >> $L; exit 1; }
nice -n 10 .venv/bin/python tailor_v10/flip_score.py --p029 >> $L 2>&1 || { echo "$(date '+%F %T') v10_flipb STOPPED (score)" >> $L; exit 1; }
echo "$(date '+%F %T') v10_flipb DONE" >> $L
