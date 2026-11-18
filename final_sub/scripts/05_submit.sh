#!/usr/bin/env bash
# Step 5: score a folder of FLAG-style lists (<track>/<Lang>_*.txt) and write the submission zip.
# usage: scripts/05_submit.sh NAME LIST_ROOT OUT.zip [CHECKPOINT]
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVM_DATA:?set FVM_DATA}"
python -m fvmatch.submit register "$1" "$2"
python -m fvmatch.submit extract "$1"
python -m fvmatch.submit score "$1" --out "$3" --ckpt "${4:-checkpoints/model.pt}"
