#!/usr/bin/env bash
# 11-17 PLAN_V step 4 (local): fold reruns (held-out training ids, split seed 0) of the V1 recipes, seeds 0-5:
# eval + dev + V0 CV + V2 eval-like trial sims per snapshot (patches_val, xrunvf.sh). Waits for chain_v1.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_v.out
until grep -q "chain_v1 ALLDONE" $XLOG; do sleep 60; done
bash tailor_v15/xrunvf.sh full vf_base_full 0 6
bash tailor_v15/xrunvf.sh p1nolate_full vf_p1nolate_full 0 6
bash tailor_v15/xrunvf.sh p3vb15_full vf_p3vb15_full 0 6
bash tailor_v15/xrunvf.sh p4b256vb15_full vf_p4b256vb15_full 0 6
bash tailor_v15/xrunvf.sh sh35_full vf_sh35_full 0 6
echo "$(date '+%F %T') chain_v2 ALLDONE" >> $XLOG
