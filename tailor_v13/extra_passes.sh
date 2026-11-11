#!/usr/bin/env bash
# tailor_v13: extra voice passes on lists_eval (estimator encoders redimnet2_b6 / ecapa2, analysis variants).
cd "$(dirname "$0")/.."
export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 10 .venv/bin/python"
for p in vgen2 vgen4 vgen5 vgen6 vgen7; do
  $PY -m tailor.extract lists_eval --pass $p --workers 6 || { echo "PASS $p FAILED"; exit 1; }
  $PY -m tailor.extract lists_eval --pass finalize_$p || { echo "FINALIZE $p FAILED"; exit 1; }
  echo "PASS $p DONE"
done
echo ALLDONE
