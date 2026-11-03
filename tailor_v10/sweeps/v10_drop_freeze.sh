#!/usr/bin/env bash
# tailor_v10 seed study follow-up (2026-11-03): fam8_pg_s6 = p029 without the 4 e_s2 members (p024 face set, no giant
# face encoder): g_peg + g_pemg, 4 kinds, seeds 0-5 = 16 runs (48 heads), p029 scoring (gender_agree.w 0.09). CPU only.
# Found post-hoc in seeds.py (best of 3 variant drops): new full 16.41 vs 16.60, CV 15.17 vs 15.09; consistent on both
# seed halves (0-2: 16.40 vs 16.59, CV 15.11 vs 15.10; 3-5: 16.34 vs 16.72, CV 15.12 vs 15.17). Bar: 0.1-0.2 gain
# with CV within 0.1 = upload candidate. Estimator = new dev estimator, not CodaBench.
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_drop_freeze.out
export TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
PY="nice -n 10 .venv/bin/python"
M="p2r1_fn_r100_clip_l12 p2r1_fn_r100_fc7_clip_l12 p2r1_mlp_l12 p2r1_fn_farl_cliph_l12"
echo "$(date '+%F %T') v10_drop_freeze start" >> $L
for s in "" _full; do
  if ls -d tailor_v7/x8/runs/*_fam8_pg_s6$s > /dev/null 2>&1; then l=""; for t in g_peg_g09 g_pemg g_peg_s345 g_pemg_s345; do for m in $M; do l+="${m}_${t}$s,"; done; done; z=$(ls -d tailor_v7/x8/runs/*_fam8_pg_s6$s | tail -1)/fam8_pg_s6$s.zip; continue; fi
  l=""; for t in g_peg_g09 g_pemg g_peg_s345 g_pemg_s345; do for m in $M; do l+="${m}_${t}$s,"; done; done
  $PY -m tv2.family fam8_pg_s6$s --ng "${l%,}" --g "${l%,}" >> $L 2>&1 || { echo "family failed" >> $L; exit 1; }
  z=$(ls -d tailor_v7/x8/runs/*_fam8_pg_s6$s | tail -1)/fam8_pg_s6$s.zip
  echo "NEW fam8_pg_s6$s: $(.venv/bin/python ground_truth_v0/new/evaluate_submission.py $z | grep OVERALL)" >> $L
done
# freeze the ORIGINAL g_peg runs (the *_g_peg_g09 runs are tv2.rescore copies without checkpoints); the system
# override sets gender_agree.w 0.09, as for p029
FULL=""; for t in g_peg g_pemg g_peg_s345 g_pemg_s345; do for m in $M; do FULL+="${m}_${t}_full,"; done; done; FULL="${FULL%,}"
$PY -m tv2.system freeze cand_fam8_pg_s6 --ng "$FULL" --g "$FULL" --snapshot voxblink2:voice=32326,face=32569 \
  --score-override "{gender_agree: {w: 0.09}}" \
  --note "tailor_v10 seed study: p029 without the e_s2 members (g_peg + g_pemg, 6 seeds)" >> $L 2>&1 || exit 1
$PY -m tv2.system verify cand_fam8_pg_s6 --zip "$z" >> $L 2>&1 || { echo "VERIFY FAILED" >> $L; exit 1; }
$PY - >> $L 2>&1 <<'PYEOF'
from tv1 import data as D, estimate as E
from tv2.system import score
pairs = D.dev_pairs()
res = score("cand_fam8_pg_s6", pairs)
E.write_dev_zip(res.sim, pairs, D.REPO / "subs" / "tailor_v10_fam8_pg_s6_full.zip")
print("zip written")
PYEOF
.venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/tailor_v10_fam8_pg_s6_full.zip >> $L 2>&1
echo "$(date '+%F %T') v10_drop_freeze DONE" >> $L
