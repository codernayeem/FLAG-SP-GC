#!/usr/bin/env bash
# YouTube-side jobs (tailor.youtube), resumable: VoxCeleb1 test faces, then VoxBlink2 once its
# official metadata (vb2_meta.tar.gz, fetched by tailor.download) is complete.
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
PY=.venv/bin/python
$PY -m tailor.youtube vox1test --workers 2
$PY -m tailor.youtube vox1test --finalize
until [ -f tailor_data/raw/youtube/_meta/vb2_meta.tar.gz.ok ]; do sleep 600; done
[ -f tailor_data/raw/youtube/_meta/vb2_candidates.parquet ] || $PY -m tailor.youtube voxblink2 --build-candidates
$PY -m tailor.youtube voxblink2 --workers 2 --english 5000
$PY -m tailor.youtube voxblink2 --finalize
