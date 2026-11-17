#!/usr/bin/env bash
# 11-17 SECOND PC: best recipe (b256 d96 vb15) + Hindi 0.35 (sh35 helps gender lists), 6 seeds; and d128. Waits for chain_g17r.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
until grep -q "chain_g17r ALLDONE\|chain_g17r STOPPED" $XLOG; do sleep 60; done
x() { echo "$(date '+%F %T') start $2" >> $XLOG; bash tailor_v15/xrun.sh "$@"; echo "$(date '+%F %T') $2 rc=$?" >> $XLOG; }
x r_b256d96vb15_s0_full r_b256d96vb15sh35_s0_full 0 6 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35
x r_b256d96vb15_s0_full r_b256d128vb15_s0_full 0 6 model.dim=128
echo "$(date '+%F %T') chain_r4 ALLDONE" >> $XLOG
