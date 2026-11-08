#!/usr/bin/env bash
# tailor_v11 pruning phase 2 (2026-11-04, USER "Do extensive pruning test. Get some real insights"): leave-one-encoder-out
# on the 4 g_pemg configs of p031, seeds 0-2, holdout + full, flip-scored. Design fixed in tailor_v11/encdrop.py.
# Each drop's bank cache files are deleted after its runs (encdrop.py cleanup; USER 2026-11-05).
# One GPU job at a time (training), flip scoring on CPU right after each pair. Resumable. Log tailor_v11/runs/v11_p2_encdrop.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v11_p2_encdrop.out
echo "$(date '+%F %T') v11_p2 start" >> $L
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for e in facenet arcface_r100 vggface_fc7 clip_vitl14 pe_core_l14 metaclip2_g14 farl_b16 clip_vith14 \
         wespeaker_r293 ecapa_sb wespeaker_r34 aud24_l12 vb2_samr100ft; do
  for m in $M; do
    for s in "" _full; do
      n=${m}_g_pemg_no_${e}$s
      d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemg$s | tail -1)
      kv=$(.venv/bin/python -c "
import yaml; c=yaml.safe_load(open('$d/config.yaml'))
side = 'face' if '$e' in c['face'] else ('voice' if '$e' in c['voice'] else '')
print(side + '=[' + ', '.join(x for x in c[side] if x != '$e') + ']' if side else '')")
      [ -z "$kv" ] && continue
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then
        echo "$(date '+%F %T') skip $n (trained)" >> $L
      else
        TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 $PY -m tv2.run $d/config.yaml --name $n --set "$kv" >> $L 2>&1
        rc=$?; echo "$(date '+%F %T') $n rc=$rc ($kv)" >> $L
        [ $rc = 0 ] || { echo "$(date '+%F %T') v11_p2 STOPPED" >> $L; exit 1; }
      fi
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
      TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" \
        $PY tailor_v11/encdrop.py score $n >> $L 2>&1 || { echo "$(date '+%F %T') v11_p2 SCORE FAILED $n" >> $L; exit 1; }
      echo "$(date '+%F %T') scored $n" >> $L
    done
  done
  TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES="" \
    $PY tailor_v11/encdrop.py cleanup $e >> $L 2>&1 || { echo "$(date '+%F %T') v11_p2 CLEANUP FAILED $e" >> $L; exit 1; }
  echo "$(date '+%F %T') ENC $e DONE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
done
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES="" \
  $PY tailor_v11/encdrop.py eval >> $L 2>&1 || { echo "$(date '+%F %T') v11_p2 EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v11_p2 DONE" >> $L
