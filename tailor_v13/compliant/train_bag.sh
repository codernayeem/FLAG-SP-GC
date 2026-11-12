#!/usr/bin/env bash
# tailor_v13/compliant: extra bag members = the fold-1 run's config on another split seed (other FLAG folds and other
# held external ids), folds 1-4, 3 seeds. Names <family>_b<split_seed>_k<fold>. Resumable.
# usage: SPLIT=1 train_bag.sh FAMILY...   log train_bag.out
cd "$(dirname "$0")/../.."
L=tailor_v13/compliant/train_bag.out
SPLIT=${SPLIT:-1}
PY="nice -n 5 .venv/bin/python"
for m in "$@"; do
  for k in 1 2 3 4; do
    n=${m}_b${SPLIT}_k$k
    if ls tailor_v7/runs/*_$n/models/seed2.pt > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n" >> $L; continue; fi
    d=$(ls -d tailor_v7/runs/*_${m}_k1 | tail -1)
    TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 \
      $PY -m tv2.run $d/config.yaml --name $n --set split_seed=$SPLIT split_fold=$k --no-est >> $L 2>&1
    rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
    [ $rc = 0 ] || { echo "$(date '+%F %T') train_bag STOPPED rc=$rc" >> $L; exit 1; }
  done
done
echo "$(date '+%F %T') train_bag ALLDONE $*" >> $L
