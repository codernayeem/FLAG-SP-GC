#!/usr/bin/env bash
# PLAN_B P4a (11-15 17:35, pre-registered after reading P3, before any P4a reading): follow-up of the two P3 winners
# (VoxBlink2 share 0.15: best 16.08 @2750, both tracks better; Hindi share 0.5: best 16.17 @1250, gender earlier).
# Same E0 as P3 (late phase on; both winners peak before step 3400). Waits for chain_p2. Read vs p1ref and p3vb15.
#   _p4vb15s6    vb15 on seeds 6-11 (is the P3 gain a seed draw?)
#   _p4vb25      VoxBlink2 0.25 (dose)
#   _p4vb15sh35  vb15 + Hindi 0.35 (both phases)
#   _p4vb15sh50  vb15 + Hindi 0.5
#   _p4flag30    FLAG 0.3 (FLAG 0.1 hurt; other direction)
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "chain_p2 ALLDONE" $L; do sleep 60; done
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true"
P=p2r1_sg_al618_mav2_snap
V="train.shares.voxblink2=0.15"
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
run _p4vb15s6 "$V seed=6"
run _p4vb25 "train.shares.voxblink2=0.25"
run _p4vb15sh35 "$V train.shares.mavv2=0.35 train.late.shares.mavv2=0.35"
run _p4vb15sh50 "$V train.shares.mavv2=0.5 train.late.shares.mavv2=0.5"
run _p4flag30 "train.shares.flag=0.3"
echo "$(date '+%F %T') chain_p4a ALLDONE" >> $L
