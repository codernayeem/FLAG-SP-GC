#!/usr/bin/env bash
# fgen pass (CLIP ViT-L/14, DINOv2-L, VGG-Face fc7) over every face source, then finalize_fgen. Resumable.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
for s in challenge nym_aug_faces mavv3 mavv1 mavv2 vox1test vox2test voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do
  if [ -f "tailor_data/features/$s/extract_report_fgen.json" ]; then echo "$s done"; continue; fi
  .venv/bin/python -m tailor.extract "$s" --pass fgen --workers 14 >> "tailor_data/logs/${s}_fgen.out" 2>&1 || { echo "$s fgen FAILED"; exit 1; }
  .venv/bin/python -m tailor.extract "$s" --pass finalize_fgen >> "tailor_data/logs/${s}_fgen.out" 2>&1 || { echo "$s finalize FAILED"; exit 1; }
  echo "$(date '+%F %T') $s fgen done"
done
echo "ALL FGEN DONE"
