#!/usr/bin/env bash
# tailor_v5 sweep queue: runs the given sweeps one after another (each resumable), after an optional PID finishes.
# bash tailor_v5/queue.sh [--after PID] b_nap [c_... ...]   (log: tailor_v5/runs/<sweep>.out)
cd "$(dirname "$0")/.."
export TV_ROOT=tailor_v5 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
if [ "$1" = "--after" ]; then while kill -0 "$2" 2>/dev/null; do sleep 60; done; shift 2; fi
for s in "$@"; do
  nice -n 5 .venv/bin/python tailor_v5/probe.py tailor_v5/sweeps/$s.yaml >> tailor_v5/runs/$s.out 2>&1
done
echo "$(date '+%F %T') queue done: $*" >> tailor_v5/runs/queue.log
