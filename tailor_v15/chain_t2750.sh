#!/usr/bin/env bash
# 11-15 07:20: the pre-registered rule R1 (argmin of held-out training-identity CV, read_valstop.py) picks step 2750
# on all 4 recipes and pooled. Retrain the 10 all10 full runs (deterministic, same streams) keeping only the step-2750
# weights (train.snap_every=2750 -> one snapshot). Leads first so a partial read is possible.
cd "$(dirname "$0")/.."
F=tailor_v15/train_full.sh; B=p2r1_sg_al618_mav2_snap; T="train.snap_every=2750"
SH35="train.shares.mavv2=0.35 train.late.shares.mavv2=0.35"
EXTRA="$T" NAMESUF=_t2750 $F $B || exit 1
EXTRA="seed=6 $T" NAMESUF=_s6_t2750 $F $B || exit 1
EXTRA="$SH35 model.dim=128 train.lr=0.0005 $T" NAMESUF=_sh35d128lr05_t2750 $F $B || exit 1
EXTRA="train.lr=0.0003 $T" NAMESUF=_lr03_t2750 $F $B || exit 1
EXTRA="model.dim=128 train.lr=0.0005 $T" NAMESUF=_d128lr05_t2750 $F $B || exit 1
EXTRA="model.dim=128 $T" NAMESUF=_d128_t2750 $F $B || exit 1
EXTRA="$SH35 $T" NAMESUF=_sh35_t2750 $F $B || exit 1
EXTRA="$SH35 train.lr=0.0003 $T" NAMESUF=_sh35lr03_t2750 $F $B || exit 1
EXTRA="model.dim=128 train.lr=0.0003 $T" NAMESUF=_d128lr03_t2750 $F $B || exit 1
EXTRA="$SH35 model.dim=128 train.lr=0.0003 $T" NAMESUF=_sh35d128lr03_t2750 $F $B || exit 1
echo "$(date '+%F %T') chain_t2750 ALLDONE" >> tailor_v15/queue.out
