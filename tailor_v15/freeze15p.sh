#!/usr/bin/env bash
# 11-15 15:40: freeze the PLAN_B P0a per-track lead (CPU). no_gender = all10 full runs @2500 (the cand_c11b members),
# gender = the 4 Hindi-0.35 runs (sh35, sh35lr03, sh35d128lr05, sh35d128lr03) @1000. Recipe-level choice, no seed
# selection; picked on the eval estimator (p0/pertrack.py, 15.92). Log tailor_v15/freeze.out
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
B=p2r1_sg_al618_mav2_snap
SUF=("" _s6 _d128lr05 _sh35 _lr03 _d128 _sh35d128lr05 _sh35lr03 _d128lr03 _sh35d128lr03)
GS=(_sh35 _sh35lr03 _sh35d128lr05 _sh35d128lr03)
NG=(); G=()
for s in "${SUF[@]}"; do NG+=("${B}${s}_full_s2500"); done
for s in "${GS[@]}"; do G+=("${B}${s}_full"); done
echo "$(date '+%F %T') freeze15p: members" >> $L
TV_ROOT=tailor_v7/x8/v15 $PY tailor_v15/snapmember.py 1000 "${G[@]}" >> $L 2>&1 || { echo "MEMBERS FAILED 1000" >> $L; exit 1; }
FR=tailor_v7/x8/v15/frz; mkdir -p $FR/runs
for d in tailor_v7/runs/* tailor_v7/x8/v15/runs/* tailor_v7/x8/v15/snapmembers/*; do ln -sfn "$(realpath $d)" $FR/runs/$(basename $d); done
export TV_ROOT=$FR
join() { local IFS=,; echo "$*"; }
NAME=cand_c15a_pt
MNG=$(join "${NG[@]}"); MG=$(join "${G[@]/%/_s1000}")
mkdir -p subs/eval/v15 subs/v15_dev
if [ ! -d tailor_data/systems/$NAME ]; then
  echo "$(date '+%F %T') freeze $NAME ng=$MNG g=$MG" >> $L
  $PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
    --ng "$MNG" --g "$MG" --snapshot voxblink2:voice=32326,face=32569 \
    --note "tailor_v15 PLAN_B P0a: per-track plain means; no_gender = 10 six-seed full runs @2500, gender = 4 Hindi-0.35 six-seed full runs @1000 (snapmember.py)" >> $L 2>&1 \
    || { echo "FREEZE FAILED $NAME" >> $L; exit 1; }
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
echo "$(date '+%F %T') freeze15p ALLDONE" >> $L
