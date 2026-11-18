#!/usr/bin/env bash
# 11-18: twin of a frozen v15 system with the same members and extra freeze flags (e.g. --face-flip);
# score override taken from the source system unless OVR is given. usage: freeze_twin.sh SRC NEW [flags...]
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out; SRC=$1; NAME=$2; shift 2
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
export TV_ROOT=tailor_v7/x8/v15/frz
read NG G O < <(.venv/bin/python -c "import json,sys; d=json.load(open('tailor_data/systems/$SRC/system.json')); t=d['tracks']; print(','.join(t['no_gender']), ','.join(t['gender']), json.dumps(d['score_override']).replace(' ', ''))")
O=${OVR:-$O}
echo "$(date '+%F %T') twin $NAME of $SRC flags=$* ovr=$O" >> $L
$PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
  --ng "$NG" --g "$G" --snapshot voxblink2:voice=32326,face=32569 --score-override "$O" "$@" \
  --note "tailor_v15 11-18: twin of $SRC ($*; score_override $O)" >> $L 2>&1 || { echo "FREEZE FAILED $NAME" >> $L; exit 1; }
$PY -c "import patches, sys; from tv2.evallists import main; sys.argv[0] = 'tv2.evallists'; main()" score eval $NAME --out subs/eval/v15/$NAME.zip >> $L 2>&1 || { echo "EVAL SCORE FAILED $NAME" >> $L; exit 1; }
$PY -c "import patches, sys; from tv1 import data as D, estimate as E; from tv2.system import score; dev = D.dev_pairs(); \
E.write_dev_zip(score(sys.argv[1], dev).sim, dev, D.REPO / 'subs/v15_dev' / (sys.argv[1] + '.zip'))" $NAME >> $L 2>&1 || echo "DEV SCORE FAILED $NAME" >> $L
chmod -R a-w tailor_data/systems/$NAME
echo "== $NAME eval:"; .venv/bin/python ground_truth_v0/eval/evaluate_submission.py subs/eval/v15/$NAME.zip 2>&1 | grep -E "heard|OVERALL"
echo "== $NAME dev:"; .venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/v15_dev/$NAME.zip 2>&1 | grep -E "heard|OVERALL"
