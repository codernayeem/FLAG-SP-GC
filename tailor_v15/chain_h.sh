#!/usr/bin/env bash
# PLAN_B P4 harvest (11-15 21:12, pre-registered before any harvest reading). Seed luck (USER 11-15: "We may also need
# seed luck"): many seeds of the best recipe per track, eval sims every 250 steps (no weight files), then per-track
# head selection on the eval estimator with the PLAN_B guards (both label sets, >= 8 heads per track, jackknife,
# selected bag reported next to the plain bag). Selected heads are retrained with weights (deterministic) to freeze.
#   gender track: the 4 Hindi-0.35 recipes of cand_c15a_pt (sh35, sh35lr03, sh35d128lr05, sh35d128lr03), seeds 6-17
#   no_gender track: batch 256 + dim 96, late phase off (P4 best: bag 15.88, head mean 16.25), seeds 6-41
# Waits for chain_p4.
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "chain_p4 ALLDONE" $L; do sleep 60; done
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true"
P=p2r1_sg_al618_mav2_snap
SH35="train.shares.mavv2=0.35 train.late.shares.mavv2=0.35"
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
run _hsh35 "$SH35 seed=6 seeds=12"
run _hsh35lr03 "$SH35 train.lr=0.0003 seed=6 seeds=12"
run _hsh35d128lr05 "$SH35 model.dim=128 train.lr=0.0005 seed=6 seeds=12"
run _hsh35d128lr03 "$SH35 model.dim=128 train.lr=0.0003 seed=6 seeds=12"
run _hb256d96 "train.late.from=1.0 train.batch=256 model.dim=96 seed=6 seeds=36"
echo "$(date '+%F %T') chain_h ALLDONE" >> $L
