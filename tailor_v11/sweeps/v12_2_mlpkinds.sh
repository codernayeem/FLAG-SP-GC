#!/usr/bin/env bash
# tailor_v12 step 2 (2026-11-08, USER "Start working. pc is ours"): new non-linear member kinds. The MLP head settings of
# p2r1_mlp_l12 (p_in 0.5, hidden 1024, p_hidden 0.6, nothing else changed) on the input sets of the 3 linear kinds of
# p032 (r100, r100+fc7, FaRL), both variants (g_peg, g_pemg), 6 seeds, holdout + full, flip-scored, then
# tailor_v11/mlpkinds.py. Existing banks only. g_peg seeds 0-2 train from the g_peg_s345 config with seed=0 (as v11_p3).
# One GPU job at a time. Resumable. Log tailor_v11/runs/v12_2_mlpkinds.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v12_2_mlpkinds.out
echo "$(date '+%F %T') v12_2 start (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
PY="nice -n 5 .venv/bin/python"
MLP="model.p_in=0.5 model.hidden=1024 model.p_hidden=0.6"
for pair in p2r1_fn_r100_clip_l12:p2r1_mlpr100_l12 p2r1_fn_r100_fc7_clip_l12:p2r1_mlpfc7r_l12 p2r1_fn_farl_cliph_l12:p2r1_mlpfarl_l12; do
  m=${pair%%:*}; k=${pair##*:}
  for tag in g_peg_s0 g_peg_s345 g_pemg g_pemg_s345; do
    case $tag in g_peg_s0) src=g_peg_s345; extra="seed=0";; *) src=$tag; extra="";; esac
    for s in "" _full; do
      n=${k}_${tag}$s
      d=$(ls -d tailor_v7/x8/runs/*_${m}_${src}$s | tail -1)
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then
        echo "$(date '+%F %T') skip $n (trained)" >> $L
      else
        TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 $PY -m tv2.run $d/config.yaml --name $n --set $MLP $extra >> $L 2>&1
        rc=$?; echo "$(date '+%F %T') $n rc=$rc (from $d)" >> $L
        [ $rc = 0 ] || { echo "$(date '+%F %T') v12_2 STOPPED" >> $L; exit 1; }
      fi
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
      TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" \
        $PY tailor_v11/encdrop.py score $n >> $L 2>&1 || { echo "$(date '+%F %T') v12_2 SCORE FAILED $n" >> $L; exit 1; }
      echo "$(date '+%F %T') scored $n" >> $L
    done
  done
  echo "$(date '+%F %T') KIND $k DONE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
done
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES="" \
  $PY tailor_v11/mlpkinds.py >> $L 2>&1 || { echo "$(date '+%F %T') v12_2 EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v12_2 DONE" >> $L
