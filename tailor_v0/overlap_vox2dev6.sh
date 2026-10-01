#!/usr/bin/env bash
# One-off speedup (2026-10-02): run vox2dev_6's voice + vattr passes alongside vox2dev_5's voice pass.
# Voice-side passes need ~2 GB of GPU memory each; face passes (~11 GB) never overlap with these.
cd "$(dirname "$0")/.."
until grep -q "\[vox2dev_5\] \[voice\] .* to do" tailor_data/logs/extract_vox2dev_5.log 2>/dev/null; do sleep 60; done
PY=.venv/bin/python
$PY -m tailor.extract vox2dev_6 --pass voice --workers 6 >> tailor_data/logs/vox2dev_6_voice.out 2>&1 && \
$PY -m tailor.extract vox2dev_6 --pass vattr --workers 6 >> tailor_data/logs/vox2dev_6_vattr.out 2>&1
echo "overlap done $(date)" >> tailor_data/logs/overlap_vox2dev6.log
