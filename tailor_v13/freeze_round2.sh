#!/usr/bin/env bash
# tailor_v13 upload round 2 (USER "go"): leaderboard tests of dev-era choices the eval-like benchmark calls ties.
# cand_v13_noage   = p032 members, age cue off (gender 0.09 on no_gender kept), face flip
# cand_v13_agengonly = p032 members, age cue (with confidence) on no_gender lists only (per-track weight)
# cand_v13_all     = every full member run with checkpoints: p032 16 + emo6 8 + al618 8 + MLP kinds 12 (nor34 pruned)
cd "$(dirname "$0")/.."
L=tailor_v13/runs/freeze_round2.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
K="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
MK="p2r1_mlpr100_l12 p2r1_mlpfc7r_l12 p2r1_mlpfarl_l12"
list() { local out=""; for t in $2; do for m in $1; do out+="${m}_${t}_full,"; done; done; echo "${out%,}"; }
P032=$(list "$K" "g_peg g_pemg g_peg_s345 g_pemg_s345")
ALL="$P032,$(list "$K" "g_peg_s0_emo6 g_pemg_emo6"),$(list "$K" "g_peg_s0_al618 g_pemg_al618"),$(list "$MK" "g_peg_s0 g_pemg g_peg_s345 g_pemg_s345")"
fz() {  # name members override note
  [ -d tailor_data/systems/$1 ] && { echo "skip $1" >> $L; return 0; }
  echo "$(date '+%F %T') freeze $1" >> $L
  $PY -m tv2.system freeze $1 --ng "$2" --g "$2" --snapshot voxblink2:voice=32326,face=32569 --score-override "$3" \
    --face-flip --note "$4" >> $L 2>&1 || { echo "FREEZE FAILED $1" >> $L; exit 1; }
  chmod -R a-w tailor_data/systems/$1
}
fz cand_v13_noage "$P032" "{gender_agree: {w: 0.09}, age_agree: {w: 0.0}}" "p032 members, age cue off (tailor_v13 round 2)"
fz cand_v13_agengonly "$P032" "{gender_agree: {w: 0.09}, age_agree: {w: {no_gender: 0.06, gender: 0.0}, conf: {s0: 8}}}" \
  "p032 members, age cue on no_gender lists only (tailor_v13 round 2)"
fz cand_v13_all "$ALL" "{gender_agree: {w: 0.09}, age_agree: {conf: {s0: 8}}}" "all 44 full member runs with checkpoints, p032 scoring (tailor_v13 round 2)"
$PY - >> $L 2>&1 <<'PYEOF'
from tv1 import data as D, estimate as E
from tv2 import evallists as EL
from tv2.system import score
dev, ev = D.dev_pairs(), EL.pairs("eval")
for n in ("cand_v13_noage", "cand_v13_agengonly", "cand_v13_all"):
    E.write_dev_zip(score(n, dev).sim, dev, D.REPO / "subs/v13_dev" / f"{n}.zip")
    E.write_dev_zip(score(n, ev, source="lists_eval").sim, ev, D.REPO / "subs/eval" / f"{n}.zip")
    print(n, "zips written", flush=True)
PYEOF
for n in cand_v13_noage cand_v13_agengonly cand_v13_all; do echo "== $n dev estimator" >> $L; .venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/v13_dev/$n.zip | grep OVERALL >> $L; done
echo DONE >> $L
