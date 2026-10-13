#!/usr/bin/env bash
# tailor_v5 B5: VoxBlink2 WeSpeaker encoders (pass vgen3) for every voice source; resumable (parts skip done items).
cd "$(dirname "$0")/.."
export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
for s in challenge mavv1 mavv2 mavv3 vox1test vox2test nym_aug_voices train_shift voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do
  nice -n 10 .venv/bin/python -m tailor.extract $s --pass vgen3 --workers 6 && nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_vgen3
  echo "$(date '+%F %T') $s rc=$?" >> tailor_v5/runs/extract_vb2enc.log
done
echo "$(date '+%F %T') ALL DONE" >> tailor_v5/runs/extract_vb2enc.log
