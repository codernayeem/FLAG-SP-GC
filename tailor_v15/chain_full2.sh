#!/usr/bin/env bash
# 16:30 11-14: after the lead fulls, full-only runs: EMA (train.ema) and pairwise stacks of the small 'less' gains.
cd "$(dirname "$0")/.."
until tail -n +7550 tailor_v15/queue.out | grep -q "train_full ALLDONE p2r1_sg_al618_mav2_dim128\|train_full STOPPED"; do sleep 30; done
tail -n +7550 tailor_v15/queue.out | grep -q "train_full STOPPED" && exit 1
F=tailor_v15/train_full.sh
EXTRA="train.ema=0.999" NAMESUF=_ema999 $F p2r1_sg_al618_mavv2_15 || exit 1
EXTRA="train.ema=0.995" NAMESUF=_ema995 $F p2r1_sg_al618_mavv2_15 || exit 1
EXTRA="model.dim=128 train.lr=0.0005" NAMESUF=_d128lr05 $F p2r1_sg_al618_mavv2_15 || exit 1
EXTRA="model.dim=128 model.p_in=0.8" NAMESUF=_d128pin08 $F p2r1_sg_al618_mavv2_15 || exit 1
EXTRA="train.lr=0.0005 model.p_in=0.8" NAMESUF=_lr05pin08 $F p2r1_sg_al618_mavv2_15 || exit 1
EXTRA="model.dim=128 model.p_in=0.8 train.lr=0.0005 train.ema=0.999" NAMESUF=_less3ema $F p2r1_sg_al618_mavv2_15 || exit 1
