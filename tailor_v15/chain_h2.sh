#!/usr/bin/env bash
# Harvest round 2 (2026-11-17 01:20; USER "can we find a better solution soon"). The 11-16 selection gain came mostly
# from the gender track (out-of-sample -1.28 g vs -0.1 ng), so the gender pool grows first: same 4 Hindi-0.35 recipes,
# seeds 18-41 (pool 18 -> 42 seeds per recipe). Then no_gender b256+d96 nolate seeds 42-77. Eval sims only, no weights;
# picked heads are retrained alone (deterministic, as chain_sel.sh) to freeze. Same selection rule as harvest_sel.py.
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true"
P=p2r1_sg_al618_mav2_snap
SH35="train.shares.mavv2=0.35 train.late.shares.mavv2=0.35"
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
echo "$(date '+%F %T') chain_h2 start" >> $L
run _h2sh35 "$SH35 seed=18 seeds=24"
run _h2sh35d128lr03 "$SH35 model.dim=128 train.lr=0.0003 seed=18 seeds=24"
run _h2sh35lr03 "$SH35 train.lr=0.0003 seed=18 seeds=24"
run _h2sh35d128lr05 "$SH35 model.dim=128 train.lr=0.0005 seed=18 seeds=24"
run _h2b256d96 "train.late.from=1.0 train.batch=256 model.dim=96 seed=42 seeds=36"
echo "$(date '+%F %T') chain_h2 ALLDONE" >> $L
