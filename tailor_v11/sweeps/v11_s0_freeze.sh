#!/usr/bin/env bash
# tailor_v11 step 0 (2026-11-03): freeze p031 = p030's 16 member runs (48 heads) + face flip averaging at scoring time
# (tv2.flip), verify against the uploaded p031 zip, then a dev dry run through the eval path (tv2.evallists on
# lists_devdry: flipped embeddings extracted from the list files on the GPU, then scored by the frozen system).
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v11_s0_freeze.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 10 .venv/bin/python"
NAME=p031_fam8_pg_s6_flip
REF=subs/tailor_v10_fam8_pg_s6_flip_full.zip
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') v11_s0 start" >> $L
FULL=""; for t in g_peg g_pemg g_peg_s345 g_pemg_s345; do for m in $M; do FULL+="${m}_${t}_full,"; done; done; FULL="${FULL%,}"
if [ ! -d tailor_data/systems/$NAME ]; then
  CUDA_VISIBLE_DEVICES="" $PY -m tv2.system freeze $NAME --ng "$FULL" --g "$FULL" --snapshot voxblink2:voice=32326,face=32569 \
    --score-override "{gender_agree: {w: 0.09}}" --face-flip \
    --note "p030 members + face flip averaging at scoring time (CodaBench p031 15.97; tailor_v11 step 0)" >> $L 2>&1 || { echo "FREEZE FAILED" >> $L; exit 1; }
fi
chmod u+w tailor_data/systems/$NAME
CUDA_VISIBLE_DEVICES="" $PY -m tv2.system verify $NAME --zip $REF >> $L 2>&1 || { echo "VERIFY FAILED" >> $L; exit 1; }
# eval path dry run: the same dev files as a registered list folder (lists_devdry), flipped embeddings from its files
$PY -m tv2.flip extract lists_devdry --system $NAME >> $L 2>&1 || { echo "FLIP EXTRACT FAILED" >> $L; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY -m tv2.flip check lists_devdry --system $NAME >> $L 2>&1 || { echo "FLIP CHECK FAILED" >> $L; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY -m tv2.evallists score devdry $NAME --out tailor_v11/runs/devdry_$NAME.zip --compare $REF >> $L 2>&1 \
  || { echo "DRY RUN FAILED" >> $L; exit 1; }
chmod -R a-w tailor_data/systems/$NAME
du -sh tailor_data/systems/$NAME >> $L
echo "$(date '+%F %T') v11_s0 DONE" >> $L
