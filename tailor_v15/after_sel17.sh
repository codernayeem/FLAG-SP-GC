#!/usr/bin/env bash
# 11-17: wait for chain_sel17, then freeze (CPU, next to the GPU harvest).
cd "$(dirname "$0")/.."
until grep -q "chain_sel17 ALLDONE\|chain_sel17 STOPPED" tailor_v15/queue.out; do sleep 60; done
grep -q "chain_sel17 ALLDONE" tailor_v15/queue.out && bash tailor_v15/freeze17.sh
