#!/usr/bin/env bash
# Run ground_v0.pipe on the 5 mirror seeds for each JSON config given on stdin (one per line); prints the MEAN line.
# Usage: ground_v0/sweeps/mirror_sweep.sh <name> < configs.txt     (log: tailor_data/work/ground_v0/<name>.out)
cd "$(dirname "$0")/../.."
export PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:. PYTHONUNBUFFERED=1
L=tailor_data/work/ground_v0/$1.out
while IFS= read -r c; do
  [ -z "$c" ] && continue
  echo "== $c" | tee -a "$L"
  nice -n 5 .venv/bin/python -m ground_v0.pipe --set mirror --name "$1" --cfg "$c" 2>&1 | grep MEAN \
    | sed -E 's/(no_gender|gender)\/(English|Bangla) [0-9.]+ //g; s/map_acc_\w+ [0-9.]+ //g' | tee -a "$L"
done
