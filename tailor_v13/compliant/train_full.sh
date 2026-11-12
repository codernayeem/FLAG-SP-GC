#!/usr/bin/env bash
# tailor_v13/compliant: final-system (_full) runs of member families: the fold-1 run's config with holdout off (all
# identities), split_fold reset, 6 seeds (0-5). Resumable. usage: train_full.sh FAMILY...   log train_full.out
cd "$(dirname "$0")/../.."
L=tailor_v13/compliant/train_full.out
PY="nice -n 5 .venv/bin/python"
for m in "$@"; do
  n=${m}_full
  if ls tailor_v7/runs/*_$n/models/seed5.pt > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n" >> $L; continue; fi
  d=$(ls -d tailor_v7/runs/*_${m}_k1 | tail -1)
  [ -f "$d/config.yaml" ] || { echo "$(date '+%F %T') STOPPED (no fold-1 run for $m)" >> $L; exit 1; }
  TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 \
    $PY -m tv2.run $d/config.yaml --name $n --set holdout=false split_fold=null seed=0 seeds=6 --no-est >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') train_full STOPPED rc=$rc" >> $L; exit 1; }
done
echo "$(date '+%F %T') train_full ALLDONE $*" >> $L
