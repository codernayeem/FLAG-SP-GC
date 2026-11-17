#!/usr/bin/env bash
# 11-17 (USER: best EER first): cand_c17a/b members with cue weights tuned on the eval estimator (p0/cuegrid17.py; plateau centre):
#   age no_gender 0.02 (was 0.06), age gender 0 (unchanged), gender_agree no_gender 0.045 (was 0.09).
# Waits for freeze17. CPU. Log tailor_v15/freeze.out
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
until grep -q "freeze17 ALLDONE" $L; do sleep 60; done
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" TV_ROOT=tailor_v7/x8/v15/frz
PY="nice -n 10 .venv/bin/python"
mem() { $PY - "$1" "$2" <<'PY'
import sys, pandas as pd
pk = pd.read_csv("tailor_v15/p0/sel17_pick.csv"); pk = pk[(pk["rank"] <= int(sys.argv[2])) & (pk.track == sys.argv[1])]
print(",".join(f"{r.sel_run}_s{r.step}" for r in pk.itertuples()))
PY
}

for spec in "cand_c17e_all8_cue 8" "cand_c17f_all12_cue 12"; do
  set -- $spec; NAME=$1; K=$2; NG=$(mem no_gender $K); G=$(mem gender $K)
  OV="{age_agree: {w: {no_gender: 0.02, gender: 0.0}}, gender_agree: {w: 0.045}}"
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME override $OV" >> $L
    $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
      --ng "$NG" --g "$G" --snapshot voxblink2:voice=32326,face=32569 --score-override "$OV" \
      --note "tailor_v15 11-17: all-pool per-track top $K heads (eval estimator, seed luck); cue weights tuned on the eval estimator (USER: best EER first)" >> $L 2>&1 \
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
echo "$(date '+%F %T') freeze17e ALLDONE" >> $L
