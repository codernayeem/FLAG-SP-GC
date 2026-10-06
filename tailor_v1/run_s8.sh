#!/usr/bin/env bash
cd "$(dirname "$0")/.."
while pgrep -f "run_s7.sh" >/dev/null; do sleep 20; done
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s8.yaml > tailor_v1/runs/logs/s8.out 2>&1
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s9.yaml > tailor_v1/runs/logs/s9.out 2>&1
