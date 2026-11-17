#!/usr/bin/env bash
# 11-17 LOCAL: best recipe (b256 d96 vb15) at dim 64 and at 6000 steps (both kinds appear in the greedy picks), 6 seeds.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue.out
x() { echo "$(date '+%F %T') start $2" >> $XLOG; bash tailor_v15/xrun.sh "$@"; echo "$(date '+%F %T') $2 rc=$?" >> $XLOG; }
x r_b256d96vb15_s0_full h5_b256d64vb15_s0_full 0 6 model.dim=64
x r_b256d96vb15_s0_full h5_b256d96vb15st6k_s0_full 0 6 train.steps=6000
echo "$(date '+%F %T') chain_h5 ALLDONE" >> $XLOG
