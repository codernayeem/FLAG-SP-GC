#!/usr/bin/env bash
# 11-17 PLAN_V step 4 (ML27): fold reruns (held-out training ids, split seed 0) of the V1 recipes, seeds 0-5:
# eval + dev + V0 CV + V2 eval-like trial sims per snapshot (patches_val, xrunvf.sh). Waits for chain_v1.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
until grep -q "chain_v1 ALLDONE" $XLOG; do sleep 60; done
bash tailor_v15/xrunvf.sh p2b256_full vf_p2b256_full 0 6
bash tailor_v15/xrunvf.sh p3sh100_full vf_p3sh100_full 0 6
bash tailor_v15/xrunvf.sh p2d64_full vf_p2d64_full 0 6
bash tailor_v15/xrunvf.sh p4b256st6k_full vf_p4b256st6k_full 0 6
bash tailor_v15/xrunvf.sh p2tau03_full vf_p2tau03_full 0 6
bash tailor_v15/xrunvf.sh r_b256d96vb15_s0_full vf_r_b256d96vb15_s0_full 0 6
bash tailor_v15/xrunvf.sh lr03_full vf_lr03_full 0 6
echo "$(date '+%F %T') chain_v2 ALLDONE" >> $XLOG
