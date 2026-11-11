#!/usr/bin/env bash
# tailor_v13 step 9 (2026-11-11, USER "Go"): which dev-era decisions transfer to eval-shaped data?
# One controlled variant per family of p032's strongest member kind (fn_r100_clip_l12, face sets g_peg_g09 and g_pemg),
# trained on FLAG folds 1-4 (= the existing fold runs' configs + the family change); read on the eval-like benchmark
# (tailor_v13/evallike.py, labelled, no eval data) and on the dev estimator from the same runs' dev_sim.
# HARD DEADLINE (default 07:50 tomorrow): no run starts with < 6 min left. Resumable: trained runs are skipped.
# usage: DEADLINE="2026-11-12 07:50" tailor_v13/sweeps/v13_families.sh [FAM...]   log tailor_v13/runs/v13_families.out
cd "$(dirname "$0")/../.."
L=tailor_v13/runs/v13_families.out
DEADLINE=${DEADLINE:-"$(date -d tomorrow +%F) 07:50"}
END=$(date -d "$DEADLINE" +%s) || exit 1
FAMS=${*:-noregion nolate nce noaud24 novb2 nope steps2k}
BASES="p2r1_fn_r100_clip_l12_g_peg_g09 p2r1_fn_r100_clip_l12_g_pemg"
sets() {  # family -> --set arguments
  case $1 in
    noregion) echo "train.id_groups={} train.late=null";;              # South Asian id groups + region-heavy late phase off
    nolate) echo "train.late=null";;                                   # two-phase sampling off (id groups kept)
    nce) echo "model.loss=nce";;                                       # SigLIP -> InfoNCE (pre-p023 loss)
    noaud24) echo "voice=[wespeaker_r293,ecapa_sb,wespeaker_r34,vb2_samr100ft]";;  # paralinguistic aud24_l12 off
    novb2) echo "voice=[wespeaker_r293,ecapa_sb,wespeaker_r34,aud24_l12]";;        # VoxBlink2 WeSpeaker off (pre-p021)
    nope) echo "face=[facenet,arcface_r100,clip_vitl14]";;             # PE-Core / MetaCLIP2 faces off (pre-p025)
    steps2k) echo "train.steps=2000";;                                 # half the training steps (less fitting)
    # round 2 (2026-11-12 04:30): push the levers the benchmark rewards more than dev did
    steps6k) echo "train.steps=6000";;
    steps8k) echo "train.steps=8000";;
    late60) echo "train.late.from=0.6";;                               # region-heavy late phase from 60% of steps
    sa2x) echo "train.shares.sa=0.2 train.shares.savb=0.2";;           # double South Asian shares (main phase)
    lateheavy) echo "train.late.shares.sa=0.35 train.late.shares.savb=0.35 train.late.shares.vox2dev=0.0";;
  esac
}
PY="nice -n 5 .venv/bin/python"
echo "$(date '+%F %T') v13_families start fams=$FAMS deadline $DEADLINE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
for f in $FAMS; do
  for fold in 1 2 3 4; do
    for b in $BASES; do
      [ "$f" = nope ] && [ "$b" != p2r1_fn_r100_clip_l12_g_peg_g09 ] && continue  # one face set left: one config
      n=${b}_${f}_k$fold
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n (trained)" >> $L; continue; fi
      left=$(( END - $(date +%s) ))
      [ $left -gt 360 ] || { echo "$(date '+%F %T') DEADLINE: stopped before $n, resume later" >> $L; exit 0; }
      d=$(ls -d tailor_v7/x8/runs/*_$b 2>/dev/null | tail -1)
      [ -f "$d/config.yaml" ] || { echo "$(date '+%F %T') STOPPED (no fold-0 run for $b)" >> $L; exit 1; }
      TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 timeout -k 60 $((left - 60)) \
        $PY -m tv2.run $d/config.yaml --name $n --set "split_fold=$fold" $(sets $f) --no-est >> $L 2>&1
      rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
      [ $rc = 0 ] || { echo "$(date '+%F %T') v13_families STOPPED rc=$rc" >> $L; exit 1; }
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
    done
  done
  echo "$(date '+%F %T') $f DONE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
done
echo "$(date '+%F %T') v13_families ALLDONE" >> $L
