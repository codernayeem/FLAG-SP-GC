#!/usr/bin/env bash
# 11-18 train-only system: steps, cues AND recipes from the V2 validation set (p0/trim18.py, p0/valtrim.py), seed 0.
#   cand_c17h_greedy8   in-sample 12.35;  cand_c17i_greedy10  12.30 (eval estimator, not CodaBench).
#   Half-split: greedy does not beat top-k out of sample (pair-specific fit). 11-17 05:50: the CPU-only retrains of the first try (CUDA hidden by this script) are redone on ML27.
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
bash tailor_v15/remote/pull_vt18.sh  # retrains on ML27 GPU (chain_vt18r), synced here
echo "$(date '+%F %T') freeze_vt18: check" >> $L
$PY tailor_v15/p0/checkg17.py valtrim_pick.csv >> $L 2>&1 || { echo "CHECKG17 FAILED" >> $L; exit 1; }
mk() { $PY - "$1" "$2" <<'PY'
import sys, pandas as pd
k, tr = int(sys.argv[1]), sys.argv[2]
pk = pd.read_csv("tailor_v15/p0/valtrim_pick.csv"); pk = pk[(pk["rank"] <= k) & (pk.track == tr)]
print(" ".join(f"{r.sel_run}:{r.step}" for r in pk.itertuples()))
PY
}
for m in $(mk 99 gender) $(mk 99 no_gender); do
  TV_ROOT=tailor_v7/x8/v15 $PY tailor_v15/snapmember.py ${m#*:} ${m%:*} >> $L 2>&1 || { echo "MEMBERS FAILED $m" >> $L; exit 1; }
done
FR=tailor_v7/x8/v15/frz; mkdir -p $FR/runs
for d in tailor_v7/runs/* tailor_v7/x8/v15/runs/* tailor_v7/x8/v15/snapmembers/*; do ln -sfn "$(realpath $d)" $FR/runs/$(basename $d); done
export TV_ROOT=$FR
mem() { local o=(); for m in $(mk $1 $2); do o+=("${m%:*}_s${m#*:}"); done; local IFS=,; echo "${o[*]}"; }
mkdir -p subs/eval/v15 subs/v15_dev
for spec in "cand_c18v_valrecipe 99"; do
  set -- $spec; NAME=$1; K=$2
  NG=$(mem $K no_gender); G=$(mem $K gender)
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME ng=$NG g=$G" >> $L
    $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
      --ng "$NG" --g "$G" --snapshot voxblink2:voice=32326,face=32569 --score-override "{age_agree: {w: {no_gender: 0.01, gender: 0.0}}, gender_agree: {w: 0.06}}" \
      --note "tailor_v15 11-17: steps from the training-data V2 validation set (early stopping, check every 500 steps, min_delta 0.2 EER: no_gender 1000, gender 1500), V2 pooled cues = current cues; every member = one recipe with seed 0 (deterministic seed rule); recipes chosen on the VALIDATION set only (p0/valtrim.py rule A: greedy on V2 v2k10 among the trimmed candidates, k at the V2 minimum); eval not used for selection" >> $L 2>&1 \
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
echo "$(date '+%F %T') freeze_vt18 ALLDONE" >> $L
