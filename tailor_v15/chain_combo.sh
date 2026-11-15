#!/usr/bin/env bash
# 03:10 11-15 (USER: "make sure u do proper combo of these ideas & leads"): after chain_snap2, 6-seed full runs with
# snapshots every 500 steps (base S:mav2_snap = S:mavv2_15 + snap_every 500) for the factorial of the full-run leads
# (Hindi share 0.35, dim 128, lr 5e-4 / 3e-4) and the late region-heavy phase moved inside the early-stop window
# (late.from 0.55 = step 2200; at 0.85 it starts at 3400, after the step-2500 snapshot). Reader read_combo.py.
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "chain_snap2 ALLDONE" $L; do sleep 30; done
F=tailor_v15/train_full.sh
B=p2r1_sg_al618_mav2_snap
SH35="train.shares.mavv2=0.35 train.late.shares.mavv2=0.35"
EXTRA="model.dim=128" NAMESUF=_d128 $F $B || exit 1
EXTRA="$SH35 model.dim=128 train.lr=0.0005" NAMESUF=_sh35d128lr05 $F $B || exit 1
EXTRA="$SH35 train.lr=0.0003" NAMESUF=_sh35lr03 $F $B || exit 1
EXTRA="model.dim=128 train.lr=0.0003" NAMESUF=_d128lr03 $F $B || exit 1
EXTRA="$SH35 model.dim=128 train.lr=0.0003" NAMESUF=_sh35d128lr03 $F $B || exit 1
EXTRA="train.late.from=0.55" NAMESUF=_late55 $F $B || exit 1
EXTRA="train.late.from=0.55 $SH35 model.dim=128 train.lr=0.0005" NAMESUF=_late55sh35d128lr05 $F $B || exit 1
echo "$(date '+%F %T') chain_combo ALLDONE" >> $L
