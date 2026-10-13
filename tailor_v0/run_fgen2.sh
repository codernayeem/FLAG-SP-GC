#!/usr/bin/env bash
# fgen2 pass (SigLIP2 so400m, LAION CLIP ViT-H/14, FaRL B/16) over every face source, then finalize_fgen2. Resumable.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
for s in challenge nym_aug_faces mavv3 mavv1 mavv2 vox1test vox2test voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do
  if [ -f "tailor_data/features/$s/extract_report_fgen2.json" ]; then echo "$s done"; continue; fi
  .venv/bin/python -m tailor.extract "$s" --pass fgen2 --workers 14 >> "tailor_data/logs/${s}_fgen2.out" 2>&1 || { echo "$s fgen2 FAILED"; exit 1; }
  .venv/bin/python -m tailor.extract "$s" --pass finalize_fgen2 >> "tailor_data/logs/${s}_fgen2.out" 2>&1 || { echo "$s finalize FAILED"; exit 1; }
  echo "$(date '+%F %T') $s fgen2 done"
done
echo "ALL FGEN2 DONE"
