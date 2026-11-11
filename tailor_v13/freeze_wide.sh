#!/usr/bin/env bash
# tailor_v13 upload slate: wide ensemble = p032's 16 members + emo6 (8) + al618 (8), equal member mean, p032 scoring.
# Chosen on dev/overfitting reasoning (USER 2026-11-11), not on the eval estimator. CPU.
cd "$(dirname "$0")/.."
L=tailor_v13/runs/freeze_wide.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
K="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
list() { local out=""; for t in $1; do for m in $K; do out+="${m}_${t}_full,"; done; done; echo "${out%,}"; }
NAME=cand_v13_wide
M="$(list "g_peg g_pemg g_peg_s345 g_pemg_s345"),$(list "g_peg_s0_emo6 g_pemg_emo6"),$(list "g_peg_s0_al618 g_pemg_al618")"
[ -d tailor_data/systems/$NAME ] || $PY -m tv2.system freeze $NAME --ng "$M" --g "$M" --snapshot voxblink2:voice=32326,face=32569 \
  --score-override "{gender_agree: {w: 0.09}, age_agree: {conf: {s0: 8}}}" --face-flip \
  --note "tailor_v13 upload slate: p032 + emo6 + al618 members (32 runs, equal mean)" >> $L 2>&1 || { echo "FREEZE FAILED" >> $L; exit 1; }
chmod -R a-w tailor_data/systems/$NAME
$PY - >> $L 2>&1 <<'PYEOF'
from tv1 import data as D, estimate as E
from tv2 import evallists as EL
from tv2.system import score
n = "cand_v13_wide"
dev, ev = D.dev_pairs(), EL.pairs("eval")
E.write_dev_zip(score(n, dev).sim, dev, D.REPO / "subs/v13_dev" / f"{n}.zip")
E.write_dev_zip(score(n, ev, source="lists_eval").sim, ev, D.REPO / "subs/eval" / f"{n}.zip")
print("zips written")
PYEOF
.venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/v13_dev/cand_v13_wide.zip >> $L 2>&1
echo DONE >> $L
