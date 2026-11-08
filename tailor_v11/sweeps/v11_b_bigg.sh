#!/usr/bin/env bash
# tailor_v11 step B (2026-11-03, USER "Start B"): OpenCLIP ViT-bigG/14 LAION-2B face encoder (pass fgen7, `clip_bigg14`,
# tailor_v0/tailor/general7.py; apache-2.0). Fixed in advance (tailor_v11/PLAN.md):
#   1. fgen7 for every face source (resumable, as fgen5/fgen6)
#   2. members g_bg = each g_pemg config with metaclip2_g14 -> clip_bigg14, seeds 0-2, holdout + full
#   3. mirrored clip_bigg14 embeddings of the dev + CV faces, flip-scored twins (_flipb)
#   4. tailor_v11/bigg.py eval: fam12_bg / fam8_bg vs p031's 3-seed twin; pass = full gain >= 0.1, CV not worse by > 0.1
# Resumable: re-run this script; finished extraction parts and runs are skipped. Log tailor_v11/runs/v11_b_bigg.out
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v11_b_bigg.out
X=tailor_v11/runs/extract_fgen7.log
echo "$(date '+%F %T') v11_b start" >> $L
for s in challenge lists_devdry vox1test vox2test mavv1 voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv2 mavv3 nym_aug_faces; do
  if grep -q "fgen7 $s rc=0" $L; then continue; fi
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass fgen7 --workers 6 >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_fgen7 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') fgen7 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v11_b STOPPED (extraction failed)" >> $L; exit 1; }
done
echo "$(date '+%F %T') FGEN7 DONE" >> $L

export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for s in "" _full; do for m in $M; do
  n=${m}_g_bg$s
  if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n (done)" >> $L; continue; fi
  d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemg$s | tail -1)
  f=$(.venv/bin/python -c "import yaml; c=yaml.safe_load(open('$d/config.yaml')); f=c['face']; assert 'metaclip2_g14' in f; print(', '.join('clip_bigg14' if e=='metaclip2_g14' else e for e in f))")
  $PY -m tv2.run $d/config.yaml --name $n --set score.gender_agree.w=0.09 "face=[$f]" >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v11_b STOPPED" >> $L; exit 1; }
done; done
for d in tailor_v7/runs/*_p2r1_*_g_bg tailor_v7/runs/*_p2r1_*_g_bg_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
echo "$(date '+%F %T') members done" >> $L

export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src
$PY tailor_v11/bigg.py flip >> $L 2>&1 || { echo "$(date '+%F %T') v11_b FLIP FAILED" >> $L; exit 1; }
export CUDA_VISIBLE_DEVICES=""
$PY tailor_v11/bigg.py score >> $L 2>&1 || { echo "$(date '+%F %T') v11_b SCORE FAILED" >> $L; exit 1; }
$PY tailor_v11/bigg.py eval >> $L 2>&1 || { echo "$(date '+%F %T') v11_b EVAL FAILED" >> $L; exit 1; }
echo "$(date '+%F %T') v11_b DONE" >> $L
