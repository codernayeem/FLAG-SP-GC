#!/usr/bin/env bash
# tailor_v12 step 4 (2026-11-08, USER "Do 2"): p032's 8 configs UNCHANGED with fresh seeds 6-8 (never seen by any
# selection), holdout + full, flip-scored, then tailor_v11/fullgap.py fresh. Tags g_peg_s678 (g_peg_s345 config, seed=6),
# g_pemg_s678 (g_pemg_s345 config, seed=6). One GPU job. Resumable. Log tailor_v11/runs/v12_4_fresh.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v12_4_fresh.out
echo "$(date '+%F %T') v12_4 fresh start (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for tag in g_peg_s678 g_pemg_s678; do
  src=${tag/s678/s345}
  for m in $M; do
    for s in "" _full; do
      n=${m}_${tag}$s
      d=$(ls -d tailor_v7/x8/runs/*_${m}_${src}$s | tail -1)
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n" >> $L; else
        TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 $PY -m tv2.run $d/config.yaml --name $n --set seed=6 >> $L 2>&1
        rc=$?; echo "$(date '+%F %T') $n rc=$rc (from $d)" >> $L
        [ $rc = 0 ] || { echo "$(date '+%F %T') v12_4 fresh STOPPED" >> $L; exit 1; }
      fi
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
      TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" \
        $PY tailor_v11/encdrop.py score $n >> $L 2>&1 || { echo "$(date '+%F %T') v12_4 fresh SCORE FAILED $n" >> $L; exit 1; }
    done
  done
  echo "$(date '+%F %T') TAG $tag DONE" >> $L
done
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES="" \
  $PY tailor_v11/fullgap.py fresh >> $L 2>&1 || { echo "$(date '+%F %T') v12_4 fresh EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v12_4 fresh ALLDONE" >> $L
