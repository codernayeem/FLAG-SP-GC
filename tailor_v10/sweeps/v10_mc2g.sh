#!/usr/bin/env bash
# tailor_v10 step 4b (2026-10-31, USER: "What next. Do it"): MetaCLIP 2 worldwide ViT-bigG/14 face encoder
# (pass fgen5, `metaclip2_g14`, tailor_v0/tailor/general5.py). The subset screen failed its trust check
# (tailor_v10/NOTES.md step 4), so the candidate is tested the decisive way. Fixed in advance:
#   1. fgen5 for every face source (as fgen4 in tailor_v8/sweeps/v8_peg.sh; resumable)
#   2. members g_pemg = each g_pemc member's config with metaclip2_vith14 -> metaclip2_g14 (p024 face set + PE-Core L
#      + MetaCLIP2 G), gender_agree.w 0.09, seeds 0-2, holdout + full
#   3. family fam12_pemg = e_s2_g09 + g_peg_g09 + g_pemg vs its 3-seed twin fam12_peg_pemc_g09 (holdout CV 15.21,
#      NEW dev estimator full 16.86). New-estimator full gain >= 0.1 with CV not worse by > 0.1 -> step 4 (seeds 3-5
#      of g_pemg, fam12_pemg_s6 = p027 with g_pemc replaced, vs p027 15.22 / 16.95 with the usual bar); else stop.
# Log tailor_v10/runs/v10_mc2g.out (extraction detail in tailor_v10/runs/extract_fgen5.log).
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_mc2g.out
X=tailor_v10/runs/extract_fgen5.log
echo "$(date '+%F %T') v10_mc2g start" >> $L
for s in challenge lists_devdry vox1test vox2test mavv1 voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv2 mavv3 nym_aug_faces; do
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass fgen5 --workers 6 >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_fgen5 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') fgen5 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_mc2g STOPPED (extraction failed)" >> $L; exit 1; }
done
echo "$(date '+%F %T') FGEN5 DONE" >> $L

export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for s in "" _full; do for m in $M; do
  d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemc$s | tail -1)
  f=$(.venv/bin/python -c "import yaml,sys; c=yaml.safe_load(open('$d/config.yaml')); f=c['face']; assert 'metaclip2_vith14' in f; print(', '.join('metaclip2_g14' if e=='metaclip2_vith14' else e for e in f))")
  $PY -m tv2.run $d/config.yaml --name ${m}_g_pemg$s --set score.gender_agree.w=0.09 "face=[$f]" >> $L 2>&1
done; done
for d in tailor_v7/runs/*_p2r1_*_g_pemg tailor_v7/runs/*_p2r1_*_g_pemg_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
echo "$(date '+%F %T') members done" >> $L
for s in "" _full; do
  l=""; for t in e_s2_g09 g_peg_g09 g_pemg; do for m in $M; do l+="${m}_${t}$s,"; done; done
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family fam12_pemg$s --ng "${l%,}" --g "${l%,}" >> $L 2>&1
  z=$(ls -d tailor_v7/x8/runs/*_fam12_pemg$s | tail -1)/fam12_pemg$s.zip
  echo "NEW fam12_pemg$s: $(.venv/bin/python ground_truth_v0/new/evaluate_submission.py $z | grep OVERALL)" >> $L
done
echo "$(date '+%F %T') v10_mc2g DONE" >> $L
