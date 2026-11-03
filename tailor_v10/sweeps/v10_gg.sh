#!/usr/bin/env bash
# tailor_v10 step 6 (2026-11-03, USER "Go" on plan item 1): both giant face encoders in one head. Fixed in advance:
#   members g_gg = each g_pemg config with pe_core_l14 -> pe_core_g14 (p024 face set + PE-Core G + MetaCLIP2-G),
#   gender_agree.w 0.09, seeds 0-2, holdout + full. Trainer: wide face banks stay in host RAM (tv1.train
#   HOST_BANK_BYTES; draws bit-identical to the GPU bank, checked 2026-11-03).
#   Families (3 seeds) vs fam12_pemg (holdout CV 15.10 / NEW dev estimator full 16.59, estimator not CodaBench):
#     fam12_gg  = e_s2_g09 + g_peg_g09 + g_gg      (g_gg replaces g_pemg)
#     fam16_gg  = e_s2_g09 + g_peg_g09 + g_pemg + g_gg (g_gg added as a 4th variant)
#   A family passes with new-estimator full gain >= 0.1 and CV not worse by > 0.1; if both pass, the lower new full
#   goes on to seeds 3-5 and its 6-seed family is compared with cand_fam12_pemg_s6 (15.09 / 16.60) with the usual
#   bar (>= 0.2 replacement, 0.1-0.2 upload candidate). Else stop. Resumable: finished runs are skipped.
# Log tailor_v10/runs/v10_gg.out
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_gg.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') v10_gg start" >> $L
for s in "" _full; do for m in $M; do
  n=${m}_g_gg$s
  if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n (done)" >> $L; continue; fi
  d=$(ls -d tailor_v7/x8/runs/*_${m}_g_pemg$s | tail -1)
  f=$(.venv/bin/python -c "import yaml; c=yaml.safe_load(open('$d/config.yaml')); f=c['face']; assert 'pe_core_l14' in f; print(', '.join('pe_core_g14' if e=='pe_core_l14' else e for e in f))")
  $PY -m tv2.run $d/config.yaml --name $n --set score.gender_agree.w=0.09 "face=[$f]" >> $L 2>&1
  rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_gg STOPPED" >> $L; exit 1; }
done; done
for d in tailor_v7/runs/*_p2r1_*_g_gg tailor_v7/runs/*_p2r1_*_g_gg_full; do ln -sfn "$PWD/$d" tailor_v7/x8/runs/; done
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
fam fam12_gg e_s2_g09 g_peg_g09 g_gg
fam fam16_gg e_s2_g09 g_peg_g09 g_pemg g_gg
echo "$(date '+%F %T') v10_gg DONE" >> $L
