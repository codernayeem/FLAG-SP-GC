#!/usr/bin/env bash
# 11-17 PLAN_V step V1 (ML27): rerun cached recipes (seeds 0-5) with dev sims per snapshot (patches_val, xrunv.sh).
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
bash tailor_v15/xrunv.sh p2b256_full v_p2b256_full 0 6
bash tailor_v15/xrunv.sh p3sh100_full v_p3sh100_full 0 6
bash tailor_v15/xrunv.sh p2d64_full v_p2d64_full 0 6
bash tailor_v15/xrunv.sh p4b256st6k_full v_p4b256st6k_full 0 6
bash tailor_v15/xrunv.sh p2tau03_full v_p2tau03_full 0 6
bash tailor_v15/xrunv.sh r_b256d96vb15_s0_full v_r_b256d96vb15_s0_full 0 6
bash tailor_v15/xrunv.sh lr03_full v_lr03_full 0 6
echo "$(date '+%F %T') chain_v1 ALLDONE" >> $XLOG
