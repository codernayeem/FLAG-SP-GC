#!/usr/bin/env bash
# 11-18: after the x18 grid (both PCs): recipe map, deterministic seed-0 selection on all pool / family only.
cd "$(dirname "$0")/.."
until grep -q "chain_x18b ALLDONE" tailor_v15/queue.out && grep -q "pull_x18 done" tailor_v15/remote/pull_x18.out 2>/dev/null; do sleep 60; done
bash tailor_v15/remote/pull_x18.sh  # one last sync (exits at once: ALLDONE present)
SP=/tmp/claude-1000/-home-vscode-FLAG-SP-GC/dc738af7-d656-44cb-8b2d-214e67585565/scratchpad
timeout 300 rsync -a --include='*/' --include='config.yaml' --exclude='*' --prune-empty-dirs kminds-pc-1:.cache/.k27/tailor_v7/x8/v15/runs/ $SP/rcfg/
cd tailor_v15/p0
export TV_ROOT=tailor_v7 PYTHONPATH=..:../../tailor_v13:../../tailor_v13/compliant:../../tailor_v1:../../tailor_v2:../../tailor_v0:../../src CUDA_VISIBLE_DEVICES=
P="nice ../../.venv/bin/python"
ls ../../tailor_data/work/v15/heads | grep -c x18_
$P recipes17.py $SP/rcfg | head -1
$P detsel.py 2>&1 | tail -16
FAMILY=1 $P detsel.py 2>&1 | tail -14
for kk in "4 4" "4 3" "3 3" "6 4" "4 1" "6 6"; do $P detpick.py $kk 2>&1 | tail -1; FAMILY=1 $P detpick.py $kk 2>&1 | tail -1 | sed 's/^/FAM /'; done
