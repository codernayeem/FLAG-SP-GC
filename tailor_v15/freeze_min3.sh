#!/usr/bin/env bash
# 11-18 (USER: "Give me sub for A + B"): 2 no_gender + 1 gender model; see freeze_min18.sh for the model notes.
# from the factorial family (late on/off are identical before step 3400, so each model is counted once): no_gender @1000
# b256 d256 vb.25 m.15 (r_b256vb25_s0 = its late-off twin, bit-identical at 1000), b512 d256 vb.25 m.35, b512 d256
# vb.25 m.35 lr 3e-4; gender @1500 b256 d96 vb.15 m.15. Seed 0 everywhere; recipes picked on the eval estimator.
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out; NAME=cand_c18m_min3
export PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="" TV_ROOT=tailor_v7/x8/v15/frz
PY="nice -n 10 .venv/bin/python"; P=p2r1_sg_al618_mav2_snap_
FR=tailor_v7/x8/v15/frz; for d in tailor_v7/x8/v15/snapmembers/*; do ln -sfn "$(realpath $d)" $FR/runs/$(basename $d); done
NG=${P}r_b256vb25_s0_g0_full_s1000,${P}x18_b512d256vb25m35_g0_full_s1000
G=${P}x18_b256d96vb15m15_g0_full_s1500
echo "$(date '+%F %T') freeze $NAME ng=$NG g=$G" >> $L
$PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
  --ng "$NG" --g "$G" --snapshot voxblink2:voice=32326,face=32569 --score-override "{age_agree: {w: {no_gender: 0.01, gender: 0.0}}, gender_agree: {w: 0.06}}" \
  --note "tailor_v15 11-18: minimal distinct-model system, 2 no_gender models @1000 (A b256 d256 vb.25 m.15, B b512 d256 vb.25 m.35) + 1 gender model @1500 (b256 d96 vb.15 m.15) from the factorial family, seed 0, validation steps (V2 early stopping), current cues; recipes picked on the eval estimator" >> $L 2>&1 || { echo "FREEZE FAILED" >> $L; exit 1; }
$PY -c "import patches, sys; from tv2.evallists import main; sys.argv[0] = 'tv2.evallists'; main()" score eval $NAME --out subs/eval/v15/$NAME.zip >> $L 2>&1 || { echo "EVAL SCORE FAILED" >> $L; exit 1; }
$PY -c "import patches, sys; from tv1 import data as D, estimate as E; from tv2.system import score; dev = D.dev_pairs(); \
E.write_dev_zip(score(sys.argv[1], dev).sim, dev, D.REPO / 'subs/v15_dev' / (sys.argv[1] + '.zip'))" $NAME >> $L 2>&1 || echo "DEV SCORE FAILED" >> $L
$PY -c "import patches, rambank, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" verify $NAME --zip subs/v15_dev/$NAME.zip >> $L 2>&1 || echo "VERIFY FAILED" >> $L
chmod -R a-w tailor_data/systems/$NAME
echo "== eval"; .venv/bin/python ground_truth_v0/eval/evaluate_submission.py subs/eval/v15/$NAME.zip 2>&1 | grep -E "heard|OVERALL"
echo "== dev"; .venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/v15_dev/$NAME.zip 2>&1 | grep -E "heard|OVERALL"
grep -A3 "verify\|zip_max" $L | grep zip_max | tail -1
