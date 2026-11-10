#!/usr/bin/env bash
# tailor_v12 step 4 (2026-11-10): FLAG K-fold holdout runs (folds 1-4; fold 0 = the existing holdout runs) for the
# candidates in tailor_v12/NOTES.md step 4. Each run = the fold-0 run's config.yaml unchanged + split_fold=k.
# HARD DEADLINE (default tomorrow 07:50): no run starts with < 12 min left. Resumable: trained runs are skipped.
# usage: DEADLINE="2026-11-11 07:50" tailor_v12/sweeps/v12b_4_kfold.sh [CAND...]    log tailor_v12/runs/v12b_4_kfold.out
cd "$(dirname "$0")/../.."
L=tailor_v12/runs/v12b_4_kfold.out
DEADLINE=${DEADLINE:-"$(date -d tomorrow +%F) 07:50"}
END=$(date -d "$DEADLINE" +%s) || exit 1
CANDS=${*:-p032 nor34 mlpk emo6 al618}
K="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
MK="p2r1_mlpr100_l12 p2r1_mlpfc7r_l12 p2r1_mlpfarl_l12"
srcs() {  # fold-0 run names of a candidate
  case $1 in
    p032) for t in g_peg_g09 g_pemg; do for k in $K; do echo ${k}_$t; done; done;;
    nor34) for t in g_peg_s0 g_pemg; do for k in $K; do echo ${k}_${t}_nor34; done; done;;
    mlpk) for t in g_peg_s0 g_pemg; do for k in $MK; do echo ${k}_$t; done; done;;
    al618|emo6) for t in g_peg_s0 g_pemg; do for k in $K; do echo ${k}_${t}_$1; done; done;;
  esac
}
PY="nice -n 5 .venv/bin/python"
echo "$(date '+%F %T') v12b_4 start cands=$CANDS deadline $DEADLINE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
for c in $CANDS; do
  for fold in 1 2 3 4; do
    for s in $(srcs $c); do
      n=${s}_k$fold
      if ls tailor_v7/runs/*_$n/result.json > /dev/null 2>&1; then echo "$(date '+%F %T') skip $n (trained)" >> $L; continue; fi
      left=$(( END - $(date +%s) ))
      [ $left -gt 720 ] || { echo "$(date '+%F %T') DEADLINE: stopped before $n, resume later" >> $L; exit 0; }
      d=$(ls -d tailor_v7/x8/runs/*_$s 2>/dev/null | tail -1); [ -n "$d" ] || d=$(ls -d tailor_v7/runs/*_$s | tail -1)
      [ -f "$d/config.yaml" ] || { echo "$(date '+%F %T') v12b_4 STOPPED (no fold-0 run for $s)" >> $L; exit 1; }
      TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 timeout -k 60 $((left - 60)) \
        $PY -m tv2.run $d/config.yaml --name $n --set "split_fold=$fold" --no-est >> $L 2>&1
      rc=$?; echo "$(date '+%F %T') $n rc=$rc (from $d)" >> $L
      [ $rc = 0 ] || { echo "$(date '+%F %T') v12b_4 STOPPED rc=$rc" >> $L; exit 1; }
      ln -sfn "$PWD/$(ls -d tailor_v7/runs/*_$n | tail -1)" tailor_v7/x8/runs/
    done
    echo "$(date '+%F %T') $c fold $fold DONE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
  done
done
echo "$(date '+%F %T') v12b_4 ALLDONE" >> $L
