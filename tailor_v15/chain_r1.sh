#!/usr/bin/env bash
# 11-17 SECOND PC (kminds-pc-1): 6 more seeds (USER: "6 seeds is enough") of the recipes whose heads rank well in the
# all pool (p0/rank17.py) + new combinations. Heads -> tailor_data/work/v15/heads/<name>/, pulled by remote/pull.sh.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
x() { bash tailor_v15/xrun.sh "$@" || exit 1; }
echo "$(date '+%F %T') chain_r1 start" >> $XLOG
x p4b256vb15_full r_b256vb15_s6_full 6 6
x p3vb15_full r_vb15_s6_full 6 6
x sh35_full r_vb15sh35_s0_full 0 6 train.shares.voxblink2=0.15
x p3sh50_full r_sh50_s6_full 6 6
x p2b256_full r_b256_s12_full 12 6
x hb256d96_full r_b256d96vb15_s0_full 0 6 train.shares.voxblink2=0.15
echo "$(date '+%F %T') chain_r1 ALLDONE" >> $XLOG
