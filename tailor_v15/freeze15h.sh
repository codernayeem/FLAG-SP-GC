#!/usr/bin/env bash
# 11-16 00:20: freeze the harvest head-selection systems (CPU), after chain_sel and p0/check_sel.py pass.
#   cand_c15b_sel12  primary (pre-registered k = 12 per track; eval est 15.22 from the head cache)
#   cand_c15c_sel8   k = 8 per track (subset of the k = 12 picks; eval est 14.90 from the head cache)
# Each pick = a 1-seed run retrained alone, weights at its step (snapmember.py). Log tailor_v15/freeze.out
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
echo "$(date '+%F %T') freeze15h: check" >> $L
$PY tailor_v15/p0/check_sel.py 12 >> $L 2>&1 || { echo "CHECK FAILED" >> $L; exit 1; }
# members: run:step lists per track and k (harvest_pick.csv order = rank)
mk() { $PY - "$1" "$2" <<'PY'
import sys, pandas as pd
k, tr = int(sys.argv[1]), sys.argv[2]
pk = pd.read_csv("tailor_v15/p0/harvest_pick.csv"); pk = pk[(pk.k == k) & (pk.track == tr)]
out = []
for r in pk.itertuples():
    rec = r.recipe.removeprefix("p4").removeprefix("h") if r.recipe in ("p4b256d96", "hb256d96") else r.recipe
    out.append(f"p2r1_sg_al618_mav2_snap_sel_{rec}_s{r.seed}_full:{r.step}")
print(" ".join(out))
PY
}
for m in $(mk 12 gender) $(mk 12 no_gender); do
  TV_ROOT=tailor_v7/x8/v15 $PY tailor_v15/snapmember.py ${m#*:} ${m%:*} >> $L 2>&1 || { echo "MEMBERS FAILED $m" >> $L; exit 1; }
done
FR=tailor_v7/x8/v15/frz; mkdir -p $FR/runs
for d in tailor_v7/runs/* tailor_v7/x8/v15/runs/* tailor_v7/x8/v15/snapmembers/*; do ln -sfn "$(realpath $d)" $FR/runs/$(basename $d); done
export TV_ROOT=$FR
mem() { local o=(); for m in $(mk $1 $2); do o+=("${m%:*}_s${m#*:}"); done; local IFS=,; echo "${o[*]}"; }
mkdir -p subs/eval/v15 subs/v15_dev
for spec in "cand_c15b_sel12 12" "cand_c15c_sel8 8"; do
  set -- $spec; NAME=$1; K=$2
  NG=$(mem $K no_gender); G=$(mem $K gender)
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME ng=$NG g=$G" >> $L
    $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
      --ng "$NG" --g "$G" --snapshot voxblink2:voice=32326,face=32569 \
      --note "tailor_v15 PLAN_B P4: per-track heads selected on the eval estimator (seed luck, USER 11-15), top $K per track; gender = Hindi-0.35 recipes @500-2000, no_gender = batch 256 + dim 96 @3000-4000; one seed per member, weights at the picked step" >> $L 2>&1 \
      || { echo "FREEZE FAILED $NAME" >> $L; continue; }
  fi
  $PY -c "import patches, sys; from tv2.evallists import main; sys.argv[0] = 'tv2.evallists'; main()" score eval $NAME \
    --out subs/eval/v15/$NAME.zip >> $L 2>&1 || echo "EVAL SCORE FAILED $NAME" >> $L
  $PY -c "import patches, sys; from tv1 import data as D, estimate as E; from tv2.system import score; dev = D.dev_pairs(); \
E.write_dev_zip(score(sys.argv[1], dev).sim, dev, D.REPO / 'subs/v15_dev' / (sys.argv[1] + '.zip'))" $NAME >> $L 2>&1 || echo "DEV SCORE FAILED $NAME" >> $L
  $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" verify $NAME \
    --zip subs/v15_dev/$NAME.zip >> $L 2>&1 || echo "VERIFY FAILED $NAME" >> $L
  chmod -R a-w tailor_data/systems/$NAME
  echo "$(date '+%F %T') $NAME eval estimator:" >> $L
  .venv/bin/python ground_truth_v0/eval/evaluate_submission.py subs/eval/v15/$NAME.zip >> $L 2>&1
done
echo "$(date '+%F %T') freeze15h ALLDONE" >> $L
