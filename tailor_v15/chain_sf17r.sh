#!/usr/bin/env bash
# 11-17 (p0/stepfix_pick.py, validation steps ng 1000 / g 1500): retrain each pick alone (seed=S seeds=1, deterministic) with weights at its step.
cd "$(dirname "$0")/.."
L=tailor_v15/queue_r.out
export TV_ROOT=tailor_v7/x8/v15
S=tailor_data/work/v15/snaps
run() {  # rundir name seed snap_every is_final step
  if [ -f $S/$2/seed$3_step$6.pt ]; then echo "$(date '+%F %T') skip $2" >> $L; return; fi
  PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 nice -n 5 .venv/bin/python tailor_v15/run15.py \
    $1/config.yaml --name $2 --set seed=$3 seeds=1 train.snap_every=$4 train.snap_save=true train.snap_eval=true --no-est >> $L 2>&1 \
    || { echo "$(date '+%F %T') chain_sf17r STOPPED $2" >> $L; exit 1; }
  if [ "$5" = 1 ]; then d=$(ls -d $TV_ROOT/runs/*_$2 | tail -1); mkdir -p $S/$2; cp $d/models/seed$3.pt $S/$2/seed$3_step$6.pt; fi
  echo "$(date '+%F %T') $2 rc=0" >> $L
}
run tailor_v7/x8/v15/runs/20261115T103239Z_p2r1_sg_al618_mav2_snap_p3vb15_full p2r1_sg_al618_mav2_snap_p3vb15_g0_full 0 1000 0 1000
run tailor_v7/x8/v15/runs/20261116T222650Z_p2r1_sg_al618_mav2_snap_r_b256vb25_s0_full p2r1_sg_al618_mav2_snap_r_b256vb25_s0_g0_full 0 1000 0 1000
run tailor_v7/x8/v15/runs/20261115T155204Z_p2r1_sg_al618_mav2_snap_hsh35lr03_full p2r1_sg_al618_mav2_snap_hsh35lr03_g7_full 7 1000 0 1000
run tailor_v7/x8/v15/runs/20261116T215527Z_p2r1_sg_al618_mav2_snap_h3_sh100_s6_full p2r1_sg_al618_mav2_snap_h3_sh100_s6_g7_full 7 1000 0 1000
run tailor_v7/x8/v15/runs/20261115T143316Z_p2r1_sg_al618_mav2_snap_p4b256vb15_full p2r1_sg_al618_mav2_snap_p4b256vb15_g5_full 5 1000 0 1000
run tailor_v7/x8/v15/runs/20261116T235613Z_p2r1_sg_al618_mav2_snap_r_b256d96vb15sh35_s0_full p2r1_sg_al618_mav2_snap_r_b256d96vb15sh35_s0_g4_full 4 1000 0 1000
run tailor_v7/x8/v15/runs/20261117T001727Z_p2r1_sg_al618_mav2_snap_h5_b256d96vb15st6k_s0_full p2r1_sg_al618_mav2_snap_h5_b256d96vb15st6k_s0_g0_full 0 1500 0 1500
run tailor_v7/x8/v15/runs/20261116T223900Z_p2r1_sg_al618_mav2_snap_r_vb25_s0_full p2r1_sg_al618_mav2_snap_r_vb25_s0_g3_full 3 1500 0 1500
run tailor_v7/x8/v15/runs/20261116T234209Z_p2r1_sg_al618_mav2_snap_h4_b256d96vb15_s6_full p2r1_sg_al618_mav2_snap_h4_b256d96vb15_s6_g6_full 6 1500 0 1500
run tailor_v7/x8/v15/runs/20261116T221151Z_p2r1_sg_al618_mav2_snap_r_b256d96vb15_s0_full p2r1_sg_al618_mav2_snap_r_b256d96vb15_s0_g0_full 0 1500 0 1500
echo "$(date '+%F %T') chain_sf17r ALLDONE" >> $L
