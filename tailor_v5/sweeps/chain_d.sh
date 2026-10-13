#!/usr/bin/env bash
# tailor_v5 D (fusion / loss study), unattended. Start detached:
#   nohup bash tailor_v5/sweeps/chain_d.sh > tailor_v5/runs/chain_d.out 2>&1 &
# 1 score-level fusion of the p021/p022 members (CPU, ~2 min; its 'mean' row must reproduce p022: CV 15.98, EST 20.65)
# 2 smoke test of every variant (stops the chain on a failure)
# 3 screen: 28 variants x probe heads a + b, seeds 0-2 (~2.5-3 h)
# 4 confirm the promising ones with seeds 10-14, 5 combine winners, 6 fam6 holdout + full of the final pick (~1.5 h),
#   7 score-level fusion of its members, 8 report -> tailor_v5/analysis/d_study.md
# Every stage is resumable (probe.py skips finished variants). Stages 4-8 follow the rules in d_select.py.
cd "$(dirname "$0")/../.."
export TV_ROOT=tailor_v5 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1
PY="nice -n 5 .venv/bin/python"
R=tailor_v5/runs
st() { echo "$(date '+%F %T') $*"; }
# WORKERS probe workers (default 1). Measured 2026-10-13: two head runs side by side on the RTX 4070 under WSL are
# 5-20x slower each (7 s -> 150 s per 1000 steps), so one worker is faster in total. FROM=3 skips stages 1-2.
WORKERS=${WORKERS:-1}; FROM=${FROM:-1}
par() { local i; for ((i = 1; i < WORKERS; i++)); do
          $PY tailor_v5/probe.py "$1" --shard $i/$WORKERS >> $R/$(basename "$1" .yaml).w$i.out 2>&1 & done
        $PY tailor_v5/probe.py "$1" --shard 0/$WORKERS >> $R/$(basename "$1" .yaml).w0.out 2>&1; wait; }
if [ "$FROM" -le 1 ]; then st "1 score fusion add100ft"; $PY tailor_v5/d_scorefuse.py add100ft || st "score fusion failed (continuing)"; fi
if [ "$FROM" -le 2 ]; then st "2 smoke"; $PY tailor_v5/d_smoke.py || { st "SMOKE FAILED, chain stopped"; exit 1; }; fi
st "3 screen"; par tailor_v5/sweeps/d_screen.yaml
st "4 confirm"; $PY tailor_v5/d_select.py confirm && par tailor_v5/sweeps/d_confirm.yaml
st "5 combine"; $PY tailor_v5/d_select.py combine && par tailor_v5/sweeps/d_combo.yaml
$PY tailor_v5/d_select.py final > $R/d_final.sets
if [ -s $R/d_final.sets ]; then
  st "6 fam6 with: $(tr '\n' ' ' < $R/d_final.sets)"; bash tailor_v5/sweeps/f_d.sh d1 $R/d_final.sets
  st "7 score fusion d1"; $PY tailor_v5/d_scorefuse.py d1 || st "score fusion failed"
else
  st "6 no winner: no family run"
fi
$PY tailor_v5/d_select.py report > /dev/null
st "CHAIN D DONE"
