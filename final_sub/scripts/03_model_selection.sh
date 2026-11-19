#!/usr/bin/env bash
# Step 3: post-hoc coordinate sensitivity sweep and component ablations over candidate settings (configs/sweep.yaml).
# Evaluates candidate settings with validation identities left out, seeds 0-2 (GPU, about 1 min per run, resumable).
# Writes results/config_validation.csv (summary), results/config_validation_runs.csv and paper/config_table.tex.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
mkdir -p "$FVM_DATA/work/sweep"
if [ ! -f "$FVM_DATA/work/sweep/runs.csv" ] && [ -f results/config_validation_runs.csv ]; then
  cp results/config_validation_runs.csv "$FVM_DATA/work/sweep/runs.csv"
fi
python -m fvmatch.sweep
python -m fvmatch.sweep --summary
python -m fvmatch.sweep --table
cp "$FVM_DATA/work/sweep/summary.csv" results/config_validation.csv
cp "$FVM_DATA/work/sweep/runs.csv" results/config_validation_runs.csv
