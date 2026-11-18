#!/usr/bin/env bash
# Step 6 (optional): sensitivity of the validation EER to the settings (configs/sweep.yaml). Each variant changes one
# setting and is trained with the validation identities left out, seeds 0-2 (GPU, about 1 min per run, resumable).
# Writes results/config_validation.csv (summary), results/config_validation_runs.csv and paper/config_table.tex.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
python -m fvmatch.sweep
python -m fvmatch.sweep --summary
python -m fvmatch.sweep --table
cp "$FVM_DATA/work/sweep/summary.csv" results/config_validation.csv
cp "$FVM_DATA/work/sweep/runs.csv" results/config_validation_runs.csv
