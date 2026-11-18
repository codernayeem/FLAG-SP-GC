#!/usr/bin/env bash
# 11-18: after the trimmed fold reruns: rule A (valtrim.py), seed-0 retrains of the picks on ML27, freeze cand_c18v_valrecipe.
cd "$(dirname "$0")/.."
until grep -q "chain_t18 ALLDONE" tailor_v15/queue.out && grep -q "pull_t18 done" tailor_v15/remote/pull_t18.out 2>/dev/null; do sleep 30; done
export TV_ROOT=tailor_v7 CUDA_VISIBLE_DEVICES=
(cd tailor_v15/p0 && PYTHONPATH=..:../../tailor_v13:../../tailor_v13/compliant:../../tailor_v1:../../tailor_v2:../../tailor_v0:../../src nice ../../.venv/bin/python valtrim.py) || exit 1
SP=/tmp/claude-1000/-home-vscode-FLAG-SP-GC/dc738af7-d656-44cb-8b2d-214e67585565/scratchpad
timeout 30 ssh kminds-pc-1 'cd ~/.cache/.k27/tailor_v7/x8/v15/runs; ls -d *_full' > $SP/remote_runs.txt
(cd tailor_v15 && ../.venv/bin/python - <<'PY'
import pandas as pd
from pathlib import Path
rr = Path("/tmp/claude-1000/-home-vscode-FLAG-SP-GC/dc738af7-d656-44cb-8b2d-214e67585565/scratchpad/remote_runs.txt").read_text().split()
pk = pd.read_csv("p0/valtrim_pick.csv")
tpl = Path("chain_fm18r.sh").read_text().split("\nrun ")[0].replace("chain_fm18r", "chain_vt18r")
lines = [f"run tailor_v7/x8/v15/runs/{sorted(x for x in rr if x.endswith('Z_' + r.run))[-1]} {r.sel_run} 0 {r.step} 0 {r.step}" for r in pk.itertuples()]
Path("chain_vt18r.sh").write_text(tpl + "\n" + "\n".join(lines) + '\necho "$(date \'+%F %T\') chain_vt18r ALLDONE" >> $L\n')
print("\n".join(lines))
PY
) && chmod +x tailor_v15/chain_vt18r.sh
scp -q tailor_v15/chain_vt18r.sh kminds-pc-1:.cache/.k27/tailor_v15/ && timeout 30 ssh kminds-pc-1 'cd ~/.cache/.k27 && (nohup setsid bash tailor_v15/chain_vt18r.sh > /dev/null 2>&1 < /dev/null &)'
bash tailor_v15/freeze_vt18.sh
sed -n '/freeze_vt18: check/,$p' tailor_v15/freeze.out | grep -E "REPRODUCED|FAILED|zip_max|heard|OVERALL|ALLDONE"
echo "== dev"; .venv/bin/python ground_truth_v0/new/evaluate_submission.py subs/v15_dev/cand_c18v_valrecipe.zip 2>&1 | grep -E "heard|OVERALL"
