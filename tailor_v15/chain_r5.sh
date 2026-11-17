#!/usr/bin/env bash
# 11-17 SECOND PC: more seeds of the best recipe (b256 d96 vb15), s12-17.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
x() { echo "$(date '+%F %T') start $2" >> $XLOG; bash tailor_v15/xrun.sh "$@"; echo "$(date '+%F %T') $2 rc=$?" >> $XLOG; }
x r_b256d96vb15_s0_full r_b256d96vb15_s12_full 12 6
echo "$(date '+%F %T') chain_r5 ALLDONE" >> $XLOG
