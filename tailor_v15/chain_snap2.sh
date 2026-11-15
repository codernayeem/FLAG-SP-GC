#!/usr/bin/env bash
# 02:45 11-15: confirmation of the early-stopping win (S:mav2_snap full, step 2500 = 16.13 vs 17.23 at 4000): the same
# full run with new seeds 6-11, then snapshot fulls of the three full-run leads (d128lr05, mavv2_35, lr03).
cd "$(dirname "$0")/.."
F=tailor_v15/train_full.sh
EXTRA="seed=6" NAMESUF=_s6 $F p2r1_sg_al618_mav2_snap || exit 1
EXTRA="model.dim=128 train.lr=0.0005" NAMESUF=_d128lr05 $F p2r1_sg_al618_mav2_snap || exit 1
EXTRA="train.shares.mavv2=0.35 train.late.shares.mavv2=0.35" NAMESUF=_sh35 $F p2r1_sg_al618_mav2_snap || exit 1
EXTRA="train.lr=0.0003" NAMESUF=_lr03 $F p2r1_sg_al618_mav2_snap || exit 1
echo "$(date '+%F %T') chain_snap2 ALLDONE" >> tailor_v15/queue.out
