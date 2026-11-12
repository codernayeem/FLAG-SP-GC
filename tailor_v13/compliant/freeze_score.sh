#!/usr/bin/env bash
# tailor_v13/compliant: freeze predefined plain-mean candidates of _full members (member scoring = each member's own
# config, training-only statistics), then score eval and dev lists. CPU. log freeze_score.out
cd "$(dirname "$0")/../.."
L=tailor_v13/compliant/freeze_score.out
export TV_ROOT=tailor_v7 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
SG=p2r1_sg_al618_full; MLP=p2r1_mlp_sg_al618_full; SA=p2r1_sg_flag_sa_full
declare -A NG G FLIP
NG[cand_c1_sgmlp]="$SG,$MLP";      G[cand_c1_sgmlp]="$SG,$MLP";      FLIP[cand_c1_sgmlp]=""
NG[cand_c1_sgmlp_flip]="$SG,$MLP"; G[cand_c1_sgmlp_flip]="$SG,$MLP"; FLIP[cand_c1_sgmlp_flip]="--face-flip"
NG[cand_c2_trk]="$SG,$SA,$MLP";    G[cand_c2_trk]="$SG,$MLP";        FLIP[cand_c2_trk]=""
bag() { echo "${1}_k1,${1}_k2,${1}_k3,${1}_k4,${1}_full"; }
SGB=$(bag p2r1_sg_al618); MLPB=$(bag p2r1_mlp_sg_al618); SAB=$(bag p2r1_sg_flag_sa)
NG[cand_c3_bag]="$SGB,$MLPB";          G[cand_c3_bag]="$SGB,$MLPB";      FLIP[cand_c3_bag]=""
NG[cand_c4_bag_trk]="$SGB,$SAB,$MLPB"; G[cand_c4_bag_trk]="$SGB,$MLPB";  FLIP[cand_c4_bag_trk]=""
bag2() { echo "$(bag $1),${1}_b1_k1,${1}_b1_k2,${1}_b1_k3,${1}_b1_k4"; }
SGB2=$(bag2 p2r1_sg_al618); MLPB2=$(bag2 p2r1_mlp_sg_al618)
NG[cand_c5_bag2]="$SGB2,$MLPB2";       G[cand_c5_bag2]="$SGB2,$MLPB2";   FLIP[cand_c5_bag2]=""
NG[cand_c3_bag_flip]="$SGB,$MLPB";     G[cand_c3_bag_flip]="$SGB,$MLPB"; FLIP[cand_c3_bag_flip]="--face-flip"
mkdir -p subs/eval/compliant subs/v13_dev/compliant
for NAME in ${*:-cand_c1_sgmlp cand_c2_trk cand_c1_sgmlp_flip}; do
  if [ ! -d tailor_data/systems/$NAME ]; then
    echo "$(date '+%F %T') freeze $NAME ng=${NG[$NAME]} g=${G[$NAME]} ${FLIP[$NAME]}" >> $L
    $PY -m tv2.system freeze $NAME --ng "${NG[$NAME]}" --g "${G[$NAME]}" --snapshot voxblink2:voice=32326,face=32569 \
      ${FLIP[$NAME]} --note "tailor_v13/compliant: plain mean of v13 intra-gender families, _full members, own member scoring" \
      >> $L 2>&1 || { echo "FREEZE FAILED $NAME" >> $L; continue; }
    chmod -R a-w tailor_data/systems/$NAME
  fi
  $PY -m tv2.evallists score eval $NAME --out subs/eval/compliant/$NAME.zip >> $L 2>&1 || echo "EVAL SCORE FAILED $NAME" >> $L
  $PY -c "import sys; from tv1 import data as D, estimate as E; from tv2.system import score; dev = D.dev_pairs(); \
E.write_dev_zip(score(sys.argv[1], dev).sim, dev, D.REPO / 'subs/v13_dev/compliant' / (sys.argv[1] + '.zip'))" $NAME \
    >> $L 2>&1 || echo "DEV SCORE FAILED $NAME" >> $L
  echo "$(date '+%F %T') $NAME done" >> $L
done
echo "$(date '+%F %T') freeze_score ALLDONE" >> $L
