#!/usr/bin/env bash
# 11-17 (p0/detpick.py FAMILY=1 4 3, seed 0, validation steps ng 1000 / g 1500): retrain each pick alone (seed=S seeds=1, deterministic) with weights at its step.
cd "$(dirname "$0")/.."
L=tailor_v15/queue_r.out
export TV_ROOT=tailor_v7/x8/v15
S=tailor_data/work/v15/snaps
run() {  # rundir name seed snap_every is_final step
  if [ -f $S/$2/seed$3_step$6.pt ]; then echo "$(date '+%F %T') skip $2" >> $L; return; fi
  PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 nice -n 5 .venv/bin/python tailor_v15/run15.py \
    $1/config.yaml --name $2 --set seed=$3 seeds=1 train.snap_every=$4 train.snap_save=true train.snap_eval=true --no-est >> $L 2>&1 \
    || { echo "$(date '+%F %T') chain_vt18r STOPPED $2" >> $L; exit 1; }
  if [ "$5" = 1 ]; then d=$(ls -d $TV_ROOT/runs/*_$2 | tail -1); mkdir -p $S/$2; cp $d/models/seed$3.pt $S/$2/seed$3_step$6.pt; fi
  echo "$(date '+%F %T') $2 rc=0" >> $L
}
run tailor_v7/x8/v15/runs/20261117T192931Z_p2r1_sg_al618_mav2_snap_x18_b256d256vb25m35_full p2r1_sg_al618_mav2_snap_x18_b256d256vb25m35_g0_full 0 1000 0 1000
run tailor_v7/x8/v15/runs/20261117T200950Z_p2r1_sg_al618_mav2_snap_x18_b512d256vb25m15lr03_full p2r1_sg_al618_mav2_snap_x18_b512d256vb25m15lr03_g0_full 0 1000 0 1000
run tailor_v7/x8/v15/runs/20261117T195247Z_p2r1_sg_al618_mav2_snap_x18_b256d256vb25m15lr03_full p2r1_sg_al618_mav2_snap_x18_b256d256vb25m15lr03_g0_full 0 1000 0 1000
run tailor_v7/x8/v15/runs/20261116T223900Z_p2r1_sg_al618_mav2_snap_r_vb25_s0_full p2r1_sg_al618_mav2_snap_r_vb25_s0_g0_full 0 1000 0 1000
run tailor_v7/x8/v15/runs/20261115T103239Z_p2r1_sg_al618_mav2_snap_p3vb15_full p2r1_sg_al618_mav2_snap_p3vb15_g0_full 0 1500 0 1500
run tailor_v7/x8/v15/runs/20261117T201710Z_p2r1_sg_al618_mav2_snap_x18_b512d96vb15m35_full p2r1_sg_al618_mav2_snap_x18_b512d96vb15m35_g0_full 0 1500 0 1500
run tailor_v7/x8/v15/runs/20261117T191528Z_p2r1_sg_al618_mav2_snap_x18_b256d96vb15m15lr03_full p2r1_sg_al618_mav2_snap_x18_b256d96vb15m15lr03_g0_full 0 1500 0 1500
run tailor_v7/x8/v15/runs/20261116T213422Z_p2r1_sg_al618_mav2_snap_r_vb15sh35_s0_full p2r1_sg_al618_mav2_snap_r_vb15sh35_s0_g0_full 0 1500 0 1500
echo "$(date '+%F %T') chain_vt18r ALLDONE" >> $L
