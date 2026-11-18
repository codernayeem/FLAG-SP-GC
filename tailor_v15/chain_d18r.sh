#!/usr/bin/env bash
# 11-18 (USER: criterion = dev est + eval est): full-data reruns (holdout=false) of the 48 distinct family models,
# seed 0, with DEV sims every 500 steps (patches_val; eval heads go to val/heads). Weights not saved.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out VAL_TRIALS=none
for spec in \
  "vdx18_b256d96vb05m15lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b256d96vb05m35lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b256d96vb15m15lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b256d96vb15m35lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b256d96vb25m15lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b256d96vb25m35lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b256d256vb05m15lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b256d256vb05m35lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b256d256vb15m15lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b256d256vb15m35lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b256d256vb25m15lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b256d256vb25m35lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b512d96vb05m15lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b512d96vb05m35lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b512d96vb15m15lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b512d96vb15m35lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b512d96vb25m15lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b512d96vb25m35lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b512d256vb05m15lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b512d256vb05m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b512d256vb15m15lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b512d256vb15m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
  "vdx18_b512d256vb25m15lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003" \
  "vdx18_b512d256vb25m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003" \
; do
  set -- $spec; n=$1; shift
  ls tailor_data/work/v15/val/p2r1_sg_al618_mav2_snap_${n}_full/dev_seed0_step4000.npy >/dev/null 2>&1 && continue
  bash tailor_v15/xrunv.sh full ${n}_full 0 1 "$@" train.snap_every=500
done
echo "$(date '+%F %T') chain_d18r ALLDONE" >> $XLOG
