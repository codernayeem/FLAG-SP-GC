#!/usr/bin/env bash
# Night 1, stage 7b: gender_agree weight 0.09 (holdout) and 0.06 on the all-identity p018 members (rescoring).
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v3 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
run() {  # src suffix, tag, sets...
  src=$1; tag=$2; shift 2
  for m in $M; do nice -n 5 .venv/bin/python -m tv2.rescore ${m}_$src ${m}_${src}_$tag --set "$@"; done
  L=$(for m in $M; do printf "%s_%s_%s," $m $src $tag; done); L=${L%,}
  nice -n 5 .venv/bin/python -m tv2.family fam6_${src}_$tag --ng $L --g $L
}
run l85 ga09 score.gender_agree.w=0.09
run l85_full ga06 score.gender_agree.w=0.06
echo QUEUE DONE
