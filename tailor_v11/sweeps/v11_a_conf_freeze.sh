#!/usr/bin/env bash
# tailor_v11 step A follow-up: candidate = p031 + age-cue confidence weighting only (s0 8, p031 cue weights), CPU.
# Post hoc (1 of 3 diagnostics); full-run estimator 15.91 vs 16.18, both seed halves -0.34 / -0.27; holdout runs mixed.
cd "$(dirname "$0")/../.."
L=tailor_v11/runs/v11_a_conf_freeze.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
NAME=cand_p031_conf
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
FULL=""; for t in g_peg g_pemg g_peg_s345 g_pemg_s345; do for m in $M; do FULL+="${m}_${t}_full,"; done; done; FULL="${FULL%,}"
echo "$(date '+%F %T') start" >> $L
[ -d tailor_data/systems/$NAME ] || $PY -m tv2.system freeze $NAME --ng "$FULL" --g "$FULL" --snapshot voxblink2:voice=32326,face=32569 \
  --score-override "{gender_agree: {w: 0.09}, age_agree: {conf: {s0: 8}}}" --face-flip \
  --note "p031 + age-cue confidence weighting (s0 8, cue weights unchanged); tailor_v11 step A, post-hoc candidate" >> $L 2>&1 || { echo "FREEZE FAILED" >> $L; exit 1; }
chmod u+w tailor_data/systems/$NAME
$PY -m tv2.system verify $NAME --zip tailor_v11/runs/a_p031_conf_full.zip >> $L 2>&1 || { echo "VERIFY FAILED" >> $L; exit 1; }
$PY - >> $L 2>&1 <<'PYEOF'
from tv1 import data as D, estimate as E
from tv2.system import score
pairs = D.dev_pairs()
E.write_dev_zip(score("cand_p031_conf", pairs).sim, pairs, D.REPO / "subs" / "tailor_v11_p031_conf_full.zip")
print("zip written")
PYEOF
.venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/tailor_v11_p031_conf_full.zip >> $L 2>&1
chmod -R a-w tailor_data/systems/$NAME
echo "$(date '+%F %T') DONE" >> $L
