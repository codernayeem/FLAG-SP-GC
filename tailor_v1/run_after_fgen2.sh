#!/usr/bin/env bash
# after fgen2: face JPEG dump (CPU) in parallel with GPU sweeps s12 then s11; fine-tune once the dump is done
cd "$(dirname "$0")/.."
L=tailor_v1/runs/logs
until grep -q "ALL FGEN2 DONE" tailor_data/logs/run_fgen2.log; do
  grep -q "FAILED" tailor_data/logs/run_fgen2.log && { echo "fgen2 failed, stop"; exit 1; }
  sleep 60
done
nice -n 10 .venv/bin/python -m tv1.dump_faces --workers 8 > tailor_data/logs/dump_faces.log 2>&1 &
DUMP=$!
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s12.yaml > $L/s12.out 2>&1
.venv/bin/python -m tv1.sweep tailor_v1/sweeps/s11.yaml > $L/s11.out 2>&1
wait $DUMP
.venv/bin/python -m tv1.finetune tailor_v1/configs/ft.yaml --name ft0 > $L/ft0.log 2>&1
echo "PIPELINE DONE"
