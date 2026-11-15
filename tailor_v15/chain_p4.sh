#!/usr/bin/env bash
# PLAN_B P4 (11-15 18:58, pre-registered after reading P2 batch arms, before any P4 reading). Replaces chain_p4a.sh
# (killed while still waiting; it had trained nothing). P2: batch is monotone (1024 17.55 > 512 16.44 > 256 15.98,
# b256 still improving at step 4000). Base = P2 base (late phase off) + batch 256. Waits for chain_p2. Read vs p2b256.
#   _p4b128       batch 128 (dose)
#   _p4b256st6k   batch 256, 6000 steps (cosine over 6000; b256 best was the last step)
#   _p4b256s6     batch 256 on seeds 6-11 (seed draw?)
#   _p4b256vb15   + VoxBlink2 0.15 (P3 winner)
#   _p4b256d96    + dim 96 (P2 winner)
#   _p4b256sh50   + Hindi 0.5 (gender track lead)
#   _p4b128st8k   batch 128, 8000 steps
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
until grep -q "chain_p2 ALLDONE" $L; do sleep 60; done
E0="train.snap_every=250 train.snap_save=false train.snap_eval=true train.late.from=1.0"
P=p2r1_sg_al618_mav2_snap
run() { NAMESUF=$1 EXTRA="$E0 $2" bash tailor_v15/train_full.sh $P || exit 1; }
run _p4b128 "train.batch=128"
run _p4b256st6k "train.batch=256 train.steps=6000"
run _p4b256s6 "train.batch=256 seed=6"
run _p4b256vb15 "train.batch=256 train.shares.voxblink2=0.15"
run _p4b256d96 "train.batch=256 model.dim=96"
run _p4b256sh50 "train.batch=256 train.shares.mavv2=0.5"
run _p4b128st8k "train.batch=128 train.steps=8000"
echo "$(date '+%F %T') chain_p4 ALLDONE" >> $L
