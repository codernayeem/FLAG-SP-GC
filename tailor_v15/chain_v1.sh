#!/usr/bin/env bash
# 11-17 PLAN_V step V1 (local): rerun cached recipes (seeds 0-5) with dev sims per snapshot (patches_val, xrunv.sh).
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_v.out
bash tailor_v15/xrunv.sh full v_base_full 0 6
bash tailor_v15/xrunv.sh p1nolate_full v_p1nolate_full 0 6
bash tailor_v15/xrunv.sh p3vb15_full v_p3vb15_full 0 6
bash tailor_v15/xrunv.sh p4b256vb15_full v_p4b256vb15_full 0 6
bash tailor_v15/xrunv.sh sh35_full v_sh35_full 0 6
echo "$(date '+%F %T') chain_v1 ALLDONE" >> $XLOG
