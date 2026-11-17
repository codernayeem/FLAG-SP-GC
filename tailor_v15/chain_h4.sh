#!/usr/bin/env bash
# 11-17 LOCAL: follow-ups of the best recipe (r_b256d96vb15: meanbest g 17.73 / ng 12.21, rank17), 6 seeds each.
# Waits for the greedy retrains (chain_g17, GPU part of freeze17h).
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue.out
until grep -q "chain_g17 ALLDONE\|chain_g17 STOPPED" tailor_v15/queue.out; do sleep 60; done
x() { echo "$(date '+%F %T') start $2" >> $XLOG; bash tailor_v15/xrun.sh "$@"; echo "$(date '+%F %T') $2 rc=$?" >> $XLOG; }
x r_b256d96vb15_s0_full h4_b256d96vb15_s6_full 6 6
x r_b256d96vb15_s0_full h4_b256d96vb25_s0_full 0 6 train.shares.voxblink2=0.25
echo "$(date '+%F %T') chain_h4 ALLDONE" >> $XLOG
