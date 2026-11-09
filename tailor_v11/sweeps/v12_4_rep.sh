#!/usr/bin/env bash
# tailor_v12 step 4 (2026-11-08, USER "Do 2": why do new members gain little from full-set training?). Reproducibility
# check: p032 configs retrained UNCHANGED (same config, same seed) as `<name>_rep`, compared with the originals by
# tailor_v11/fullgap.py. Usage: v12_4_rep.sh RUN_NAME... Log tailor_v11/runs/v12_4_rep.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v12_4_rep.out
PY="nice -n 5 .venv/bin/python"
for o in "$@"; do
  n=${o}_rep
  d=$(ls -d tailor_v7/x8/runs/*_$o | tail -1)
  if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n" >> $L; else
    TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 $PY -m tv2.run $d/config.yaml --name $n >> $L 2>&1
    rc=$?; echo "$(date '+%F %T') $n rc=$rc (from $d)" >> $L; [ $rc = 0 ] || exit 1
  fi
  ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
done
echo "$(date '+%F %T') v12_4 batch done: $*" >> $L
