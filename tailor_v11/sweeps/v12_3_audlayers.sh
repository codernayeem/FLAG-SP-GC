#!/usr/bin/env bash
# tailor_v12 step 3 (2026-11-08): the 8 p032 configs retrained with two more layers of the audeering 24-layer model
# (aud24_l6 + aud24_l18, a low and a high layer next to l12; extracted 2026-10-08), nothing else changed. Gate = seeds
# 0-2 (tags g_peg_s0, g_pemg); usage: v12_3_audlayers.sh [TAG...] (default the gate tags). Bar in tailor_v11/audlayers.py.
# g_peg seeds 0-2 train from the g_peg_s345 config with seed=0 (as v11_p3). One GPU job. Resumable.
# Log tailor_v11/runs/v12_3_audlayers.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v12_3_audlayers.out
TAGS=${*:-g_peg_s0 g_pemg}
echo "$(date '+%F %T') v12_3 start tags=$TAGS (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
VOICE="voice=[wespeaker_r293, ecapa_sb, wespeaker_r34, aud24_l12, vb2_samr100ft, aud24_l6, aud24_l18]"
for tag in $TAGS; do
  case $tag in g_peg_s0) src=g_peg_s345; extra="seed=0";; *) src=$tag; extra="";; esac
  for m in $M; do
    for s in "" _full; do
      n=${m}_${tag}_al618$s
      d=$(ls -d tailor_v7/x8/runs/*_${m}_${src}$s | tail -1)
      .venv/bin/python -c "import yaml; c=yaml.safe_load(open('$d/config.yaml')); assert c['voice']==['wespeaker_r293','ecapa_sb','wespeaker_r34','aud24_l12','vb2_samr100ft'], c['voice']" \
        || { echo "$(date '+%F %T') v12_3 STOPPED (unexpected voice list in $d)" >> $L; exit 1; }
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then
        echo "$(date '+%F %T') skip $n (trained)" >> $L
      else
        TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 $PY -m tv2.run $d/config.yaml --name $n --set "$VOICE" $extra >> $L 2>&1
        rc=$?; echo "$(date '+%F %T') $n rc=$rc (from $d)" >> $L
        [ $rc = 0 ] || { echo "$(date '+%F %T') v12_3 STOPPED" >> $L; exit 1; }
      fi
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
      TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" \
        $PY tailor_v11/encdrop.py score $n >> $L 2>&1 || { echo "$(date '+%F %T') v12_3 SCORE FAILED $n" >> $L; exit 1; }
      echo "$(date '+%F %T') scored $n" >> $L
    done
  done
  echo "$(date '+%F %T') TAG $tag DONE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
done
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES="" \
  $PY tailor_v11/audlayers.py >> $L 2>&1 || { echo "$(date '+%F %T') v12_3 EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v12_3 ALLDONE" >> $L
