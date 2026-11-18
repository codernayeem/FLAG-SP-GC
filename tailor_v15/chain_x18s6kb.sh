#!/usr/bin/env bash
# 11-18: local helper after chain_x18: ML27's grid list from the END; each finished run's heads go to ML27 so its
# chain (forward order) skips them (skip check = seed0_step6000.npy present).
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue.out
until grep -q "chain_x18s6k ALLDONE" $XLOG; do sleep 60; done
H=tailor_data/work/v15/heads/p2r1_sg_al618_mav2_snap_
for spec in \
  "x18s6k_b512d256vb25m35nl train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb25m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d256vb25m15nllr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb25m15nl train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb25m15 train.batch=512 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d256vb15m35nllr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb15m35lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d256vb15m35 train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d256vb15m15nl train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb15m15lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d256vb05m35nllr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb05m35nl train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb05m35 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d256vb05m15nllr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d256vb05m15lr03 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d256vb05m15 train.batch=512 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d96vb25m35nl train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb25m35lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d96vb25m15nllr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb25m15nl train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb25m15 train.batch=512 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d96vb15m35nllr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb15m35lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d96vb15m35 train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d96vb15m15nl train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb15m15lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d96vb05m35nllr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb05m35nl train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb05m35 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b512d96vb05m15nllr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b512d96vb05m15lr03 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b512d96vb05m15 train.batch=512 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d256vb25m35nl train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb25m35lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b256d256vb25m15nllr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb25m15nl train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb25m15 train.batch=256 model.dim=256 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d256vb15m35nllr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb15m35lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b256d256vb15m35 train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d256vb15m15nl train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb15m15lr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b256d256vb05m35nllr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb05m35nl train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb05m35 train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d256vb05m15nllr03 train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d256vb05m15 train.batch=256 model.dim=256 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d96vb25m35nllr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb25m35lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b256d96vb25m35 train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d96vb25m15nl train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb25m15lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.25 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b256d96vb15m35nllr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb15m35nl train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb15m35 train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d96vb15m15nllr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb15m15 train.batch=256 model.dim=96 train.shares.voxblink2=0.15 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d96vb05m35nllr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb05m35lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.0003 train.steps=6000" \ \
  "x18s6k_b256d96vb05m35 train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35 train.lr=0.001 train.steps=6000" \ \
  "x18s6k_b256d96vb05m15nl train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.001 train.late.from=1.0 train.steps=6000" \ \
  "x18s6k_b256d96vb05m15lr03 train.batch=256 model.dim=96 train.shares.voxblink2=0.05 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.lr=0.0003 train.steps=6000" \ \
; do
  set -- $spec; n=$1; shift
  ls $H${n}_full/seed0_step6000.npy >/dev/null 2>&1 && continue
  timeout 20 ssh kminds-pc-1 "ls ~/.cache/.k27/$H${n}_full/seed0_step6000.npy" >/dev/null 2>&1 && continue
  timeout 20 ssh kminds-pc-1 "ls -d ~/.cache/.k27/$H${n}_full" >/dev/null 2>&1 && break  # ML27 is on it: met in the middle
  bash tailor_v15/xrun.sh full ${n}_full 0 1 "$@" && timeout 300 rsync -a $H${n}_full kminds-pc-1:.cache/.k27/tailor_data/work/v15/heads/
done
echo "$(date '+%F %T') chain_x18s6kb ALLDONE" >> $XLOG
