#!/usr/bin/env bash
# PLAN_B P3 (11-15 15:10, pre-registered before any P3 reading): data distribution on the base recipe, 6-seed full runs,
# eval sims every 250 steps. Lead from P0: Hindi-0.35 heads at step 1000 carry the gender lists (per-track bag 15.92).
# Waits for chain_p1. Shares are relative weights (tv2.train.identity_weights normalises).
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "chain_p1 ALLDONE" $L; do sleep 60; done
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true"
P=p2r1_sg_al618_mav2_snap
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
run _p3sh50 "train.shares.mavv2=0.5 train.late.shares.mavv2=0.5"
run _p3sh70 "train.shares.mavv2=0.7 train.late.shares.mavv2=0.7"
run _p3sh100 "train.shares.mavv2=1.0 train.late.shares.mavv2=1.0"
run _p3sa2 "train.shares.sa=0.2 train.shares.savb=0.2"
run _p3vb15 "train.shares.voxblink2=0.15"
run _p3flag10 "train.shares.flag=0.1"
run _p3nomav1 "train.shares.mavv1=0 train.late.shares.mavv1=0"
run _p3aug "train.aug=true"
echo "$(date '+%F %T') chain_p3 ALLDONE" >> $L
