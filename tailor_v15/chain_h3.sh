#!/usr/bin/env bash
# 11-17 LOCAL PC: after chain_h2's running h2sh35 job: 6 seeds per recipe (USER), diverse recipes (p0/rank17.py).
cd "$(dirname "$0")/.."
while ps -eo args | grep -q "^\.venv/bin/python tailor_v15/run15.py .*h2sh35_full"; do sleep 30; done
x() { bash tailor_v15/xrun.sh "$@" || exit 1; }
echo "$(date '+%F %T') chain_h3 start" >> tailor_v15/queue.out
x p4b256vb15_full h3_b256vb15sh35_s0_full 0 6 train.shares.mavv2=0.35 train.late.shares.mavv2=0.35
x p3sh100_full h3_sh100_s6_full 6 6
x p4b256st6k_full h3_b256st6k_s6_full 6 6
x p3vb15_full h3_vb15d96_s0_full 0 6 model.dim=96
x hb256d96_full h3_b256d96_s42_full 42 12
echo "$(date '+%F %T') chain_h3 ALLDONE" >> tailor_v15/queue.out
