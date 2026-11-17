#!/usr/bin/env bash
# 11-17 SECOND PC: VoxBlink2 share 0.25 follow-up on the two best recipes (vb 0.15 won), 6 seeds each.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
x() { echo "$(date '+%F %T') start $2" >> $XLOG; bash tailor_v15/xrun.sh "$@"; echo "$(date '+%F %T') $2 rc=$?" >> $XLOG; }
x p4b256vb15_full r_b256vb25_s0_full 0 6 train.shares.voxblink2=0.25
x p3vb15_full r_vb25_s0_full 0 6 train.shares.voxblink2=0.25
echo "$(date '+%F %T') chain_r3 ALLDONE" >> $XLOG
