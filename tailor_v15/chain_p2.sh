#!/usr/bin/env bash
# PLAN_B P2 (11-15 15:25, pre-registered before any P2 reading): regularisers / capacity, one factor at a time, on the
# P1 winner = base recipe with the final region-heavy phase off (train.late.from=1.0: ties at the best step, flattest
# tail). P1 showed the mid-schedule gain is overfitting with more training (an LR floor makes the tail worse), so the
# arms target overfitting. 6-seed full runs, eval sims every 250 steps. Read vs p1nolate. Waits for chain_p3.
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "chain_p3 ALLDONE" $L; do sleep 60; done
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true train.late.from=1.0"
P=p2r1_sg_al618_mav2_snap
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
run _p2d64 "model.dim=64"
run _p2d96 "model.dim=96"
run _p2lr02 "train.lr=0.0002"
run _p2tau03 "model.tau=0.03"
run _p2tau07 "model.tau=0.07"
run _p2tau10 "model.tau=0.10"
run _p2b256 "train.batch=256"
run _p2b1024 "train.batch=1024"
run _p2ls01 "model.label_smooth=0.1"
run _p2bd02 "model.block_drop=0.2"
run _p2bd04 "model.block_drop=0.4"
run _p2wg0 "model.w_wg=0.0"
run _p2wg2 "model.w_wg=2.0"
echo "$(date '+%F %T') chain_p2 ALLDONE" >> $L
