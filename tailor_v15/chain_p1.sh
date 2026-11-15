#!/usr/bin/env bash
# PLAN_B P1 (11-15 15:35): mechanism of the mid-schedule gain on the base recipe (S:mavv2_15 = mav2_snap k1 config).
# final phase (late.from 0.85) on/off x LR after warmup: cosine to 0 | floor 0.3 | constant. 6-seed full runs,
# eval sims every 250 steps (train.snap_eval, no weight files). p1ref doubles as a determinism / scoring-path check.
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true"
P=p2r1_sg_al618_mav2_snap
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
run _p1ref ""
run _p1nolate "train.late.from=1.0"
run _p1floor3 "train.lr_floor=0.3"
run _p1nolatefloor3 "train.late.from=1.0 train.lr_floor=0.3"
run _p1const "train.lr_floor=1.0"
run _p1nolateconst "train.late.from=1.0 train.lr_floor=1.0"
echo "$(date '+%F %T') chain_p1 ALLDONE" >> $L
