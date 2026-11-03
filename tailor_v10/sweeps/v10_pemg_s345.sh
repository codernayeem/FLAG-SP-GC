#!/usr/bin/env bash
# tailor_v10 step 4c (2026-11-03): v10_mc2g passed its fixed rule (fam12_pemg holdout CV 15.10 vs 15.21, NEW dev
# estimator full 16.59 vs 16.86, estimator not CodaBench), so step 4 of that rule runs. Fixed in advance:
#   seeds 3-5 of the 4 g_pemg members (each g_pemg run's own config.yaml, seed=3), holdout + full;
#   fam12_pemg_s6 = p027 (fam12_g09_s6) with g_pemc_g09 + g_pemc_s345 replaced by g_pemg + g_pemg_s345;
#   vs p027 (CV 15.22 / NEW full 16.95): gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload
#   candidate. fam12_pemg_s345 = seeds 3-5 alone (retraining noise). Resumable: finished runs are skipped.
# Log tailor_v10/runs/v10_pemg_s345.out
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_pemg_s345.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') v10_pemg_s345 start" >> $L
for s in "" _full; do for m in $M; do
  n=${m}_g_pemg_s345$s
  if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n (done)" >> $L; continue; fi
  d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemg$s | tail -1)
  $PY -m tv2.run $d/config.yaml --name $n --set seed=3 score.gender_agree.w=0.09 >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_pemg_s345 STOPPED" >> $L; exit 1; }
done; done
for d in tailor_v7/runs/*_p2r1_*_g_pemg_s345 tailor_v7/runs/*_p2r1_*_g_pemg_s345_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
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
fam fam12_pemg_s345 e_s2_s345 g_peg_s345 g_pemg_s345
fam fam12_pemg_s6 e_s2_g09 g_peg_g09 g_pemg e_s2_s345 g_peg_s345 g_pemg_s345
echo "$(date '+%F %T') v10_pemg_s345 DONE" >> $L
