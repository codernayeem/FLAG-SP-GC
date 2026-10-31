#!/usr/bin/env bash
# tailor_v9 step 7 (2026-10-31): 3 more seeds (3-5) for every member of fam12_peg_pemc_g09 (e_s2 + g_peg + g_pemc,
# holdout + full), same configs (each run's own config.yaml) + gender_agree.w 0.09. Fixed in advance:
#   fam*_s6 = members' seeds 0-2 (rescored *_g09) + seeds 3-5; fam*_s345 = seeds 3-5 alone (retraining noise).
#   The 6-seed family replaces its 3-seed twin unless both CV and the new estimator (full) are worse by > 0.1.
# Log tailor_v9/runs/v9_seeds.out
cd "$(dirname "$0")/../.."
L=tailor_v9/runs/v9_seeds.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') v9_seeds start" >> $L
for s in "" _full; do for t in e_s2 g_peg g_pemc; do for m in $M; do
  d=$(ls -d tailor_v7/x8/runs/*_${m}_$t$s | tail -1)
  $PY -m tv2.run $d/config.yaml --name ${m}_${t}_s345$s --set seed=3 score.gender_agree.w=0.09 >> $L 2>&1
done; done; done
for d in tailor_v7/runs/*_p2r1_*_s345 tailor_v7/runs/*_p2r1_*_s345_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
echo "$(date '+%F %T') members done" >> $L
fam() {  # name, member suffix tags...
  local n=$1; shift
  for s in "" _full; do
    local l="" t m; for t in "$@"; do for m in $M; do l+="${m}_${t}$s,"; done; done
    TV_ROOT=tailor_v7/x8 $PY -m tv2.family $n$s --ng "${l%,}" --g "${l%,}" >> $L 2>&1
  done
}
fam fam12_s345 e_s2_s345 g_peg_s345 g_pemc_s345
fam fam12_g09_s6 e_s2_g09 g_peg_g09 g_pemc_g09 e_s2_s345 g_peg_s345 g_pemc_s345
fam fam8_s345 e_s2_s345 g_peg_s345
fam fam8_g09_s6 e_s2_g09 g_peg_g09 e_s2_s345 g_peg_s345
echo "$(date '+%F %T') v9_seeds DONE" >> $L
