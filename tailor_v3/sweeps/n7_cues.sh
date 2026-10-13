#!/usr/bin/env bash
# Night 1, stage 7: scoring-cue weights for the p018 holdout members (rescoring saved models, no retraining).
# Default cues: degender on gender lists, gender_agree 0.03 on no_gender, age_agree 0.06 on both.
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v3 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
run() {  # tag, sets...
  tag=$1; shift
  for m in $M; do nice -n 5 .venv/bin/python -m tv2.rescore ${m}_l85 ${m}_l85_$tag --set "$@"; done
  L=$(for m in $M; do printf "%s_l85_%s," $m $tag; done); L=${L%,}
  nice -n 5 .venv/bin/python -m tv2.family fam6_l85_$tag --ng $L --g $L
}
run age03 score.age_agree.w=0.03
run age09 score.age_agree.w=0.09
run age0 "score.age_agree.w=0.0"
run ga0 score.gender_agree.w=0.0
run ga06 score.gender_agree.w=0.06
run nodeg "score.degender=[]"
echo QUEUE DONE
