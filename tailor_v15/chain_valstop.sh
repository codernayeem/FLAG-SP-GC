#!/usr/bin/env bash
# 11-15 05:40 (USER "Go"): indicator-based early stopping. Fold runs k1-k4 (held-out TRAINING identities, 3 seeds)
# with held-out CV every 250 steps, no weight files (train.snap_save=false). Rule is applied to the CV curve by
# read_valstop.py; the eval estimator only checks the step the rule picks afterwards.
cd "$(dirname "$0")/.."
tailor_v15/queue.sh S:vs_base S:vs_sh35d128lr05 S:vs_lr03 S:vs_d128lr05 || exit 1
echo "$(date '+%F %T') chain_valstop ALLDONE" >> tailor_v15/queue.out
