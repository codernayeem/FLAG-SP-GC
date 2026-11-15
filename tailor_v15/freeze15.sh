#!/usr/bin/env bash
# tailor_v15: freeze predefined plain-mean candidates (as tailor_v13/compliant/freeze_score.sh), then score eval and
# dev lists. Members may live in tailor_v7/runs or tailor_v7/x8/v15/runs: a temporary run root of symlinks
# (tailor_v7/x8/v15/frz/runs) is the TV_ROOT. CPU. usage: freeze15.sh NAME...   log tailor_v15/freeze.out
cd "$(dirname "$0")/.."
L=tailor_v15/freeze.out
FR=tailor_v7/x8/v15/frz
mkdir -p $FR/runs
for d in tailor_v7/runs/* tailor_v7/x8/v15/runs/*; do ln -sfn "$(realpath $d)" $FR/runs/$(basename $d); done
export TV_ROOT=$FR PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
bag() { echo "${1}_k1,${1}_k2,${1}_k3,${1}_k4,${1}_full"; }
bag2() { echo "$(bag $1),${1}_b1_k1,${1}_b1_k2,${1}_b1_k3,${1}_b1_k4"; }
S=p2r1_sg_al618; L2=p2r1_mlp_sg_al618_late_mav2
declare -A NG G
NG[cand_c7_l2bag]="$(bag $S),$(bag $L2)";    G[cand_c7_l2bag]="${NG[cand_c7_l2bag]}"
NG[cand_c7b_l2bag2]="$(bag2 $S),$(bag2 $L2)"; G[cand_c7b_l2bag2]="${NG[cand_c7b_l2bag2]}"
# round 2 (15:12): linear family with MAV-Celeb v2 Hindi alone (SH = S:mavv2_15 bag + S:late_mav2 folds)
SH=p2r1_sg_al618_mavv2_15; SHL=p2r1_sg_al618_late_mav2
NG[cand_c8_sh]="$(bag $SH),${SHL}_k1,${SHL}_k2,${SHL}_k3,${SHL}_k4"; G[cand_c8_sh]="${NG[cand_c8_sh]}"
NG[cand_c8b_sh2]="$(bag2 $SH),${SHL}_k1,${SHL}_k2,${SHL}_k3,${SHL}_k4"; G[cand_c8b_sh2]="${NG[cand_c8b_sh2]}"
# round 3b (19:25): c8b + the p032-face-set Hindi family (P), plain mean
P=p2r1_sg_al618_mav2_p032face
NG[cand_c9_shp]="${NG[cand_c8b_sh2]},$(bag2 $P)"; G[cand_c9_shp]="${NG[cand_c9_shp]}"
# round 10 (15:35, 11-14): the less3 stack (dim 128, p_in 0.8, lr 5e-4 on S:mavv2_15) as a c8-style bag
L3=p2r1_sg_al618_mav2_less3
NG[cand_c10_l3]="$(bag2 $L3)"; G[cand_c10_l3]="${NG[cand_c10_l3]}"
NG[cand_c10b_l3shl]="$(bag2 $L3),${SHL}_k1,${SHL}_k2,${SHL}_k3,${SHL}_k4"; G[cand_c10b_l3shl]="${NG[cand_c10b_l3shl]}"
mkdir -p subs/eval/v15 subs/v15_dev
for NAME in "$@"; do
  [ -n "${NG[$NAME]}" ] || { echo "unknown $NAME" >> $L; continue; }
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME ng=${NG[$NAME]} g=${G[$NAME]}" >> $L
    $PY -c "import patches, sys; from tv2.system import main; sys.argv[0] = 'tv2.system'; main()" freeze $NAME \
      --ng "${NG[$NAME]}" --g "${G[$NAME]}" --snapshot voxblink2:voice=32326,face=32569 \
      --note "tailor_v15: plain mean of fold-bag families, own member scoring" >> $L 2>&1 \
      || { echo "FREEZE FAILED $NAME" >> $L; continue; }
    chmod -R a-w tailor_data/systems/$NAME
  fi
  $PY -c "import patches, sys; from tv2.evallists import main; sys.argv[0] = 'tv2.evallists'; main()" score eval $NAME \
    --out subs/eval/v15/$NAME.zip >> $L 2>&1 || echo "EVAL SCORE FAILED $NAME" >> $L
  $PY -c "import patches, sys; from tv1 import data as D, estimate as E; from tv2.system import score; dev = D.dev_pairs(); \
E.write_dev_zip(score(sys.argv[1], dev).sim, dev, D.REPO / 'subs/v15_dev' / (sys.argv[1] + '.zip'))" $NAME \
    >> $L 2>&1 || echo "DEV SCORE FAILED $NAME" >> $L
  echo "$(date '+%F %T') $NAME done" >> $L
done
echo "$(date '+%F %T') freeze15 ALLDONE" >> $L
