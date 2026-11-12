#!/usr/bin/env bash
# tailor_v13/compliant step B (2026-11-12): controlled test of the intra-gender loss (model.w_wg) and same-gender hard
# batches on p032's best member kind, FLAG folds 1-4 (identities held out of each fold feed the eval-like benchmark).
# Only the named setting changes against the existing fold runs p2r1_fn_r100_clip_l12_g_peg_g09_k<fold>.
# No eval or dev data is used for any choice. Resumable: trained runs are skipped.
# usage: tailor_v13/compliant/sweep_wg.sh [FAM...]     log tailor_v13/compliant/sweep_wg.out
cd "$(dirname "$0")/../.."
L=tailor_v13/compliant/sweep_wg.out
FAMS=${*:-wg05 wg1 wg1hard}
BASES=${BASES:-p2r1_fn_r100_clip_l12_g_peg_g09}
sets() {
  case $1 in
    wg05) echo "model.w_wg=0.5";;
    wg1) echo "model.w_wg=1.0";;
    wg2) echo "model.w_wg=2.0";;
    wg1hard) echo "model.w_wg=1.0 train.hard_batches=0.35 train.hard_ids=64";;
    hard) echo "train.hard_batches=0.35 train.hard_ids=64";;
    steps6k) echo "train.steps=6000";;
    steps8k) echo "train.steps=8000";;
    late60) echo "train.late.from=0.6";;
    sa2x) echo "train.shares.sa=0.2 train.shares.savb=0.2";;
    lateheavy) echo "train.late.shares.sa=0.35 train.late.shares.savb=0.35 train.late.shares.vox2dev=0.0";;
    s8late60) echo "train.steps=8000 train.late.from=0.6";;
    *) echo "UNKNOWN"; return 1;;
  esac
}
PY="nice -n 5 .venv/bin/python"
echo "$(date '+%F %T') sweep_wg start fams=$FAMS bases=$BASES" >> $L
for f in $FAMS; do
  s=$(sets $f) || { echo "unknown family $f" >> $L; exit 1; }
  for fold in 1 2 3 4; do
    for b in $BASES; do
      n=${b}_${f}_k$fold
      if ls tailor_v7/runs/*_$n/models/seed2.pt > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n" >> $L; continue; fi
      d=$(ls -d tailor_v7/x8/runs/*_$b 2>/dev/null | tail -1)
      [ -f "$d/config.yaml" ] || { echo "$(date '+%F %T') STOPPED (no fold-0 run for $b)" >> $L; exit 1; }
      TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 \
        $PY -m tv2.run $d/config.yaml --name $n --set "split_fold=$fold" $s --no-est >> $L 2>&1
      rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
      [ $rc = 0 ] || { echo "$(date '+%F %T') sweep_wg STOPPED rc=$rc" >> $L; exit 1; }
    done
  done
  echo "$(date '+%F %T') $f DONE" >> $L
done
echo "$(date '+%F %T') sweep_wg ALLDONE" >> $L
