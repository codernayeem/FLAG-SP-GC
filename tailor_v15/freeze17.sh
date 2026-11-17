#!/usr/bin/env bash
# 11-17: freeze the all-pool per-track selections (p0/sel17.py rule) after chain_sel17 + p0/check17.py pass (CPU).
#   cand_c17a_all8   primary: top 8 per track (head-cache eval est 13.99)
#   cand_c17b_all12  top 12 per track (14.09; top 8 is a subset)
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
echo "$(date '+%F %T') freeze17: check" >> $L
$PY tailor_v15/p0/check17.py >> $L 2>&1 || { echo "CHECK17 FAILED" >> $L; exit 1; }
mk() { $PY - "$1" "$2" <<'PY'
import sys, pandas as pd
k, tr = int(sys.argv[1]), sys.argv[2]
pk = pd.read_csv("tailor_v15/p0/sel17_pick.csv"); pk = pk[(pk["rank"] <= k) & (pk.track == tr)]
print(" ".join(f"{r.sel_run}:{r.step}" for r in pk.itertuples()))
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
for spec in "cand_c17a_all8 8" "cand_c17b_all12 12"; do
  set -- $spec; NAME=$1; K=$2
  NG=$(mem $K no_gender); G=$(mem $K gender)
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME ng=$NG g=$G" >> $L
    $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
      --ng "$NG" --g "$G" --snapshot voxblink2:voice=32326,face=32569 \
      --note "tailor_v15 11-17: per-track heads selected on the eval estimator (seed luck, USER 11-15) from all v15 recipes, top $K per track; one seed per member, weights at the picked step" >> $L 2>&1 \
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
echo "$(date '+%F %T') freeze17 ALLDONE" >> $L
