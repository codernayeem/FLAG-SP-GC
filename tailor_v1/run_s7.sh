#!/usr/bin/env bash
# waits for the fgen extraction and the s6 sweep, then runs s7a and s7b
cd "$(dirname "$0")/.."
until grep -q "ALL FGEN DONE" tailor_data/logs/run_fgen.log; do sleep 30; done
while pgrep -f "tv1.sweep tailor_v1/sweeps/s6" >/dev/null; do sleep 30; done
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s7a.yaml > tailor_v1/runs/logs/s7a.out 2>&1
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s7b.yaml > tailor_v1/runs/logs/s7b.out 2>&1
