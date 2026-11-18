#!/usr/bin/env bash
# 11-18 (USER: seed ensembles): seeds 1-5 (full data, dev sims every 500 steps, eval heads to val/heads) of 8 key
# family models; seed 0 comes from chain_d18. Runs after chain_d18r.
cd "$(dirname "$0")/.."
until grep -q "chain_d18r ALLDONE" tailor_v15/queue_r.out; do sleep 30; done
export XLOG=tailor_v15/queue_r.out VAL_TRIALS=none
for spec in \
  "vsx18_b256d256vb25m15 train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001" \
  "vsx18_b512d256vb05m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vsx18_b512d256vb25m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vsx18_b512d256vb05m15 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001" \
; do
  set -- $spec; n=$1; shift
  ls tailor_data/work/v15/val/p2r1_sg_al618_mav2_snap_${n}_full/dev_seed5_step4000.npy >/dev/null 2>&1 && continue
  bash tailor_v15/xrunv.sh full ${n}_full 1 5 "$@" train.snap_every=500
done
echo "$(date '+%F %T') chain_s18r ALLDONE" >> $XLOG
