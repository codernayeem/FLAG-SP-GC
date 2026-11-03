#!/usr/bin/env bash
# tailor_v10 step 4b resume after a power cut (load shedding): same chain and rule as v10_mc2g.sh, but skips work that
# is complete: extracted sources (the extractor resumes from its last complete part anyway) and member runs that
# already have result.json + dev_sim.parquet (an interrupted run leaves a dir without result.json; it is retrained).
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_mc2g.out
X=tailor_v10/runs/extract_fgen5.log
echo "$(date '+%F %T') resume (power cut)" >> $L
for s in challenge lists_devdry vox1test vox2test mavv1 voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv2 mavv3 nym_aug_faces; do
  [ -f tailor_data/features/$s/metaclip2_g14/emb.npy ] && grep -q "fgen5 $s rc=0" $L && continue
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass fgen5 --workers 6 --retry-errors >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_fgen5 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') fgen5 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_mc2g STOPPED (extraction failed)" >> $L; exit 1; }
done
echo "$(date '+%F %T') FGEN5 DONE" >> $L

export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for s in "" _full; do for m in $M; do
  done_run=$(for r in tailor_v7/runs/*_${m}_g_pemg$s; do [ -f $r/result.json ] && [ -f $r/dev_sim.parquet ] && echo $r; done | tail -1)
  [ -n "$done_run" ] && { echo "skip ${m}_g_pemg$s (done: $done_run)" >> $L; continue; }
  d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemc$s | tail -1)
  f=$(.venv/bin/python -c "import yaml; c=yaml.safe_load(open('$d/config.yaml')); f=c['face']; assert 'metaclip2_vith14' in f; print(', '.join('metaclip2_g14' if e=='metaclip2_vith14' else e for e in f))")
  $PY -m tv2.run $d/config.yaml --name ${m}_g_pemg$s --set score.gender_agree.w=0.09 "face=[$f]" >> $L 2>&1
done; done
for d in tailor_v7/runs/*_p2r1_*_g_pemg tailor_v7/runs/*_p2r1_*_g_pemg_full; do [ -f $d/result.json ] && ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
echo "$(date '+%F %T') members done" >> $L
for s in "" _full; do
  l=""; for t in e_s2_g09 g_peg_g09 g_pemg; do for m in $M; do l+="${m}_${t}$s,"; done; done
  TV_ROOT=tailor_v7/x8 $PY -m tv2.family fam12_pemg$s --ng "${l%,}" --g "${l%,}" >> $L 2>&1
  z=$(ls -d tailor_v7/x8/runs/*_fam12_pemg$s | tail -1)/fam12_pemg$s.zip
  echo "NEW fam12_pemg$s: $(.venv/bin/python ground_truth_v0/new/evaluate_submission.py $z | grep OVERALL)" >> $L
done
echo "$(date '+%F %T') v10_mc2g DONE" >> $L
