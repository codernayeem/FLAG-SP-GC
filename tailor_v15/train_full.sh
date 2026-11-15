#!/usr/bin/env bash
# tailor_v15: _full (final-system) runs of families: the family's k1 config with holdout off, split_fold null,
# 6 seeds. Optional env: EXTRA (more --set overrides) and NAMESUF (run name = PREFIX$NAMESUF_full). Runs under TV_ROOT=tailor_v7/x8/v15. usage: train_full.sh FAMILY_RUN_PREFIX...  (e.g.
# p2r1_mlp_sg_al618_late_mav2). Runner run15.py (patches load; harmless for plain configs). Log tailor_v15/queue.out
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
export TV_ROOT=tailor_v7/x8/v15
PY="nice -n 5 .venv/bin/python"
for m in "$@"; do
  n=${m}${NAMESUF}_full
  if compgen -G "$TV_ROOT/runs/*_$n/models/seed5.pt" > /dev/null; then echo "$(date '+%F %T') skip $n" >> $L; continue; fi
  d=$(ls -d $TV_ROOT/runs/*_${m}_k1 tailor_v7/runs/*_${m}_k1 2>/dev/null | tail -1)
  [ -f "$d/config.yaml" ] || { echo "$(date '+%F %T') STOPPED (no k1 run for $m)" >> $L; exit 1; }
  PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 \
    $PY tailor_v15/run15.py $d/config.yaml --name $n --set holdout=false split_fold=null seed=0 seeds=6 $EXTRA --no-est >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') train_full STOPPED rc=$rc" >> $L; exit 1; }
done
echo "$(date '+%F %T') train_full ALLDONE $*" >> $L
