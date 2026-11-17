#!/usr/bin/env bash
# 11-17 SECOND PC: switch to 6 seeds (USER). chain_r1 (old 12-seed version, started before the edit) did b256vb15 s6-17
# and vb15 s6-17; its vb15+sh35 job is stopped once seed 5 is written (6 seeds, s0-5). Then the rest at 6 seeds.
cd "$(dirname "$0")/.."
export XLOG=tailor_v15/queue_r.out
H=tailor_data/work/v15/heads/p2r1_sg_al618_mav2_snap_r_vb15sh35_s0_full
until [ $(ls $H/seed5_step*.npy 2>/dev/null | wc -l) -ge 16 ]; do sleep 15; done
sleep 5
ps -eo pid,args | awk '($2=="bash" && $3 ~ /(chain_r1|xrun).sh$/) || $3 ~ /run15.py$/ {print $1}' | xargs -r kill
sleep 5
echo "$(date '+%F %T') chain_r2 start (chain_r1 stopped after vb15sh35 s0-5)" >> $XLOG
x() { bash tailor_v15/xrun.sh "$@" || exit 1; }
x p3sh50_full r_sh50_s6_full 6 6
x p2b256_full r_b256_s12_full 12 6
x hb256d96_full r_b256d96vb15_s0_full 0 6 train.shares.voxblink2=0.15
echo "$(date '+%F %T') chain_r2 ALLDONE" >> $XLOG
