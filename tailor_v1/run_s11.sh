#!/usr/bin/env bash
cd "$(dirname "$0")/.."
while pgrep -f "tailor_v1/run_s10.sh" >/dev/null; do sleep 20; done
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s11.yaml > tailor_v1/runs/logs/s11.out 2>&1
