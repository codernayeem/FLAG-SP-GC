#!/usr/bin/env bash
# 16:55 11-14: early-stopping study, after chain_full2. Smoke test (40 steps, snaps every 20), then S:mav2_snap (k1-k4,
# 4000 steps, snaps every 500, per-snapshot fold CV), S:mav2_snap8k (8000 steps, every 1000), and the same two as
# 6-seed full runs (eval curve only).
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "mavv2_15_less3ema_full rc=\|train_full STOPPED" $L; do sleep 30; done
grep -q "train_full STOPPED" <(tail -n 400 $L) && exit 1
TV_ROOT=tailor_v7/x8/v15 PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 nice -n 5 .venv/bin/python \
  tailor_v15/run15.py tailor_v7/x8/v15/runs/20261112T215004Z_p2r1_sg_al618_mavv2_15_k1/config.yaml --name p2r1_sg_al618_snapsmoke_k1 --set split_fold=1 train.shares.mavv2=0.15 train.late.shares.mavv2=0.15 train.steps=40 \
  train.snap_every=20 seeds=1 --no-est >> $L 2>&1
echo "$(date '+%F %T') snapsmoke rc=$?" >> $L
ls tailor_data/work/v15/snaps/p2r1_sg_al618_snapsmoke_k1/seed0_step20.pt tailor_data/work/v15/snaps/p2r1_sg_al618_snapsmoke_k1/cv_seed0.json || { echo "$(date '+%F %T') snapsmoke FAILED" >> $L; exit 1; }
tailor_v15/queue.sh S:mav2_snap S:mav2_snap8k || exit 1
tailor_v15/train_full.sh p2r1_sg_al618_mav2_snap p2r1_sg_al618_mav2_snap8k
