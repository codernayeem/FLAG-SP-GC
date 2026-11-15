#!/usr/bin/env bash
# 11-15 13:20: freeze snapshot-member systems (CPU). Members = snapshot weights of the all10 full runs
# (snapmember.py), then tv2.system freeze + verify, eval zip (tv2.evallists) and dev zip, eval estimator.
#   cand_c11_cv2750  step 2750 = pre-registered R1 on held-out TRAINING-identity CV (read_valstop.py)
#   cand_c11b_ev2500 step 2500 = picked on the eval estimator (comparison)
# log tailor_v15/freeze.out
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
B=p2r1_sg_al618_mav2_snap
SUF=("" _s6 _d128lr05 _sh35 _lr03 _d128 _sh35d128lr05 _sh35lr03 _d128lr03 _sh35d128lr03)
R2750=(); R2500=()
for s in "${SUF[@]}"; do R2750+=("${B}${s}_t2750_full"); R2500+=("${B}${s}_full"); done
echo "$(date '+%F %T') freeze15s: members" >> $L
TV_ROOT=tailor_v7/x8/v15 $PY tailor_v15/snapmember.py 2750 "${R2750[@]}" >> $L 2>&1 || { echo "MEMBERS FAILED 2750" >> $L; exit 1; }
TV_ROOT=tailor_v7/x8/v15 $PY tailor_v15/snapmember.py 2500 "${R2500[@]}" >> $L 2>&1 || { echo "MEMBERS FAILED 2500" >> $L; exit 1; }
FR=tailor_v7/x8/v15/frz; mkdir -p $FR/runs
for d in tailor_v7/runs/* tailor_v7/x8/v15/runs/* tailor_v7/x8/v15/snapmembers/*; do ln -sfn "$(realpath $d)" $FR/runs/$(basename $d); done
export TV_ROOT=$FR
join() { local IFS=,; echo "$*"; }
declare -A M
M[cand_c11_cv2750]=$(join "${R2750[@]/%/_s2750}")
M[cand_c11b_ev2500]=$(join "${R2500[@]/%/_s2500}")
mkdir -p subs/eval/v15 subs/v15_dev
for NAME in cand_c11_cv2750 cand_c11b_ev2500; do
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME ${M[$NAME]}" >> $L
    $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
      --ng "${M[$NAME]}" --g "${M[$NAME]}" --snapshot voxblink2:voice=32326,face=32569 \
      --note "tailor_v15: plain mean of 10 six-seed full runs, weights at a fixed step of the 4000-step schedule (snapmember.py)" >> $L 2>&1 \
      || { echo "FREEZE FAILED $NAME" >> $L; continue; }
  fi
  $PY -c "import patches, sys; from tv2.evallists import main; sys.argv[0] = 'tv2.evallists'; main()" score eval $NAME \
    --out subs/eval/v15/$NAME.zip >> $L 2>&1 || echo "EVAL SCORE FAILED $NAME" >> $L
  $PY -c "import patches, sys; from tv1 import data as D, estimate as E; from tv2.system import score; dev = D.dev_pairs(); \
E.write_dev_zip(score(sys.argv[1], dev).sim, dev, D.REPO / 'subs/v15_dev' / (sys.argv[1] + '.zip'))" $NAME >> $L 2>&1 || echo "DEV SCORE FAILED $NAME" >> $L
  $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" verify $NAME \
    --zip subs/v15_dev/$NAME.zip >> $L 2>&1 || echo "VERIFY FAILED $NAME" >> $L
  chmod -R a-w tailor_data/systems/$NAME  # write-once, after verify wrote verify_dev.zip
  echo "$(date '+%F %T') $NAME eval estimator:" >> $L
  .venv/bin/python ground_truth_v0/eval/evaluate_submission.py subs/eval/v15/$NAME.zip >> $L 2>&1
  echo "$(date '+%F %T') $NAME done" >> $L
done
echo "$(date '+%F %T') freeze15s ALLDONE" >> $L
