#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
while pgrep -f "sweeps/n7_cue[s]" > /dev/null; do sleep 30; done
export TV_ROOT=tailor_v3 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
nice -n 5 .venv/bin/python -m tv2.sweep tailor_v3/sweeps/n8_diverse.yaml
echo QUEUE DONE
