#!/usr/bin/env bash
# tailor_v10 step 7 (2026-11-03, USER "Go" on plan item 2): SigLIP 2 giant face encoder (pass fgen6, `siglip2_g16`,
# tailor_v0/tailor/general6.py; WebLI, apache-2.0). Starts after v10_gg ends (one GPU job at a time). Fixed in advance:
#   1. fgen6 for every face source (resumable, as fgen5)
#   2. members g_pes2 = each g_pemg config with metaclip2_g14 -> siglip2_g16 (p024 face set + PE-Core L + SigLIP2-G),
#      gender_agree.w 0.09, seeds 0-2, holdout + full
#   3. families (3 seeds) vs fam12_pemg (holdout CV 15.10 / NEW dev estimator full 16.59, estimator not CodaBench):
#        fam12_s2  = e_s2_g09 + g_peg_g09 + g_pes2        (SigLIP2-G in place of MetaCLIP2-G)
#        fam16_s2  = e_s2_g09 + g_peg_g09 + g_pemg + g_pes2 (added as a 4th variant)
#      pass = new-estimator full gain >= 0.1 with CV not worse by > 0.1. Seeds 3-5 of a passing family are a separate
#      step, compared with the best 6-seed system at that time with the usual bar.
# Resumable: re-run this script; finished extraction parts and runs are skipped. Log tailor_v10/runs/v10_s2g.out
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_s2g.out
X=tailor_v10/runs/extract_fgen6.log
echo "$(date '+%F %T') v10_s2g start (waiting for v10_gg)" >> $L
until grep -qE "v10_gg (DONE|STOPPED)" tailor_v10/runs/v10_gg.out 2>/dev/null; do sleep 60; done
for s in challenge lists_devdry vox1test vox2test mavv1 voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv2 mavv3 nym_aug_faces; do
  if grep -q "fgen6 $s rc=0" $L; then continue; fi
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass fgen6 --workers 6 >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_fgen6 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') fgen6 $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_s2g STOPPED (extraction failed)" >> $L; exit 1; }
done
echo "$(date '+%F %T') FGEN6 DONE" >> $L

export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
for s in "" _full; do for m in $M; do
  n=${m}_g_pes2$s
  if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n (done)" >> $L; continue; fi
  d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemg$s | tail -1)
  f=$(.venv/bin/python -c "import yaml; c=yaml.safe_load(open('$d/config.yaml')); f=c['face']; assert 'metaclip2_g14' in f; print(', '.join('siglip2_g16' if e=='metaclip2_g14' else e for e in f))")
  $PY -m tv2.run $d/config.yaml --name $n --set score.gender_agree.w=0.09 "face=[$f]" >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_s2g STOPPED" >> $L; exit 1; }
done; done
for d in tailor_v7/runs/*_p2r1_*_g_pes2 tailor_v7/runs/*_p2r1_*_g_pes2_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
echo "$(date '+%F %T') members done" >> $L
fam() {  # name, member suffix tags...
  local n=$1; shift
  for s in "" _full; do
    local l="" t m; for t in "$@"; do for m in $M; do l+="${m}_${t}$s,"; done; done
    TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n$s --ng "${l%,}" --g "${l%,}" >> $L 2>&1
    local z=$(ls -d tailor_v7/x8/runs/*_$n$s | tail -1)/$n$s.zip
    echo "NEW $n$s: $(.venv/bin/python ground_truth_v0/new/evaluate_submission.py $z | grep OVERALL)" >> $L
  done
}
fam fam12_s2 e_s2_g09 g_peg_g09 g_pes2
fam fam16_s2 e_s2_g09 g_peg_g09 g_pemg g_pes2
echo "$(date '+%F %T') v10_s2g DONE" >> $L
