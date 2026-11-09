#!/usr/bin/env bash
# tailor_v12 step 8 (2026-11-09): the 8 p032 configs with late FLAG share 0.5 (others scaled by 0.5/0.7), nothing else. Gate = seeds
# 0-2 (tags g_peg_s0, g_pemg); usage: v12_8_flagw.sh [TAG...] (default the gate tags). Bar in tailor_v11/flagw.py.
# g_peg seeds 0-2 train from the g_peg_s345 config with seed=0 (as v11_p3). One GPU job. Resumable.
# Log tailor_v11/runs/v12_8_flagw.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v12_8_flagw.out
TAGS=${*:-g_peg_s0 g_pemg}
echo "$(date '+%F %T') v12_8 start tags=$TAGS (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
LATE="train.late.shares={flag: 0.5, mavv1: 0.0357, mavv3: 0, vox2dev: 0.0357, vox2test: 0.0179, voxblink2: 0.0179, sa: 0.1786, savb: 0.1786}"
for tag in $TAGS; do
  case $tag in g_peg_s0) src=g_peg_s345; extra="seed=0";; *) src=$tag; extra="";; esac
  for m in $M; do
    for s in "" _full; do
      n=${m}_${tag}_fl50$s
      d=$(ls -d tailor_v7/x8/runs/*_${m}_${src}$s | tail -1)
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then
        echo "$(date '+%F %T') skip $n (trained)" >> $L
      else
        TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 $PY -m tv2.run $d/config.yaml --name $n --set "$LATE" $extra >> $L 2>&1
        rc=$?; echo "$(date '+%F %T') $n rc=$rc (from $d)" >> $L
        [ $rc = 0 ] || { echo "$(date '+%F %T') v12_8 STOPPED" >> $L; exit 1; }
      fi
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
      TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" \
        $PY tailor_v11/encdrop.py score $n >> $L 2>&1 || { echo "$(date '+%F %T') v12_8 SCORE FAILED $n" >> $L; exit 1; }
      echo "$(date '+%F %T') scored $n" >> $L
    done
  done
  echo "$(date '+%F %T') TAG $tag DONE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
done
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES="" \
  $PY tailor_v11/flagw.py >> $L 2>&1 || { echo "$(date '+%F %T') v12_8 EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v12_8 ALLDONE" >> $L
