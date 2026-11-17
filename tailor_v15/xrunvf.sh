#!/usr/bin/env bash
# runv FOLD (PLAN_V step 4, held-out training ids of split seed 0): harvest helper for both PCs (local and kminds-pc-1). Trains SEEDS seeds of an existing run's recipe (its own
# runv: config.yaml) with eval sims every 250 steps (no weight files). usage: xrun.sh RUN NEWNAME SEED0 NSEEDS [extra --set]
# runv: Log tailor_v15/queue.out (local) / tailor_v15/queue_r.out (remote, when XLOG is set).
cd "$(dirname "$0")/.."
L=${XLOG:-tailor_v15/queue.out}
export TV_ROOT=tailor_v7/x8/v15
d=$(ls -d $TV_ROOT/runs/*_p2r1_sg_al618_mav2_snap_$1 2>/dev/null | head -1)
[ -f "$d/config.yaml" ] || { echo "$(date '+%F %T') xrun STOPPED (no config for $1)" >> $L; exit 1; }
n=p2r1_sg_al618_mav2_snap_$2
PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 nice -n 5 .venv/bin/python tailor_v15/runv.py \
  $d/config.yaml --name $n --set holdout=true split_fold=null seed=$3 seeds=$4 train.snap_every=250 train.snap_save=false \
  train.snap_eval=true ${@:5} --no-est >> $L 2>&1
rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L; exit $rc
