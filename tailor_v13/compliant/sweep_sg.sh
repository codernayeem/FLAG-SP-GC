#!/usr/bin/env bash
# tailor_v13/compliant step E (2026-11-12, USER "Go"): one-change variants of the sg_al618 family, folds 1-4, 3 seeds,
# pre-registered in NOTES.md E before any reading. Names <base>_<fam>_k<fold>. Resumable.
# usage: sweep_sg.sh [FAM...]     log tailor_v13/compliant/sweep_sg.out
cd "$(dirname "$0")/../.."
L=tailor_v13/compliant/sweep_sg.out
FAMS=${*:-peg siglip wg0 mav steps6k}
B=${BASE:-p2r1_sg_al618}
sets() {
  case $1 in
    peg) echo "face=[facenet,arcface_r100,farl_b16,clip_vith14,pe_core_g14,metaclip2_g14]";;
    siglip) echo "model.loss=siglip";;
    wg0) echo "model.w_wg=0.0";;
    mav) echo "train.shares.mavv1=0.1 train.late.shares.mavv1=0.1";;
    steps6k) echo "train.steps=6000";;
    *) return 1;;
  esac
}
PY="nice -n 5 .venv/bin/python"
echo "$(date '+%F %T') sweep_sg start base=$B fams=$FAMS" >> $L
for f in $FAMS; do
  s=$(sets $f) || { echo "unknown family $f" >> $L; exit 1; }
  for k in 1 2 3 4; do
    n=${B}_${f}_k$k
    if ls tailor_v7/runs/*_$n/models/seed2.pt > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n" >> $L; continue; fi
    d=$(ls -d tailor_v7/runs/*_${B}_k1 | tail -1)
    TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 \
      $PY -m tv2.run $d/config.yaml --name $n --set split_fold=$k $s --no-est >> $L 2>&1
    rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
    [ $rc = 0 ] || { echo "$(date '+%F %T') sweep_sg STOPPED rc=$rc" >> $L; exit 1; }
  done
  echo "$(date '+%F %T') $f DONE" >> $L
done
echo "$(date '+%F %T') sweep_sg ALLDONE" >> $L
