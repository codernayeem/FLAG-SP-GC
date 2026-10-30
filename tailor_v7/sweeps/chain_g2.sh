#!/usr/bin/env bash
# tailor_v7 (2026-10-27): resume of chain_g.sh after the WSL restart of 2026-10-26 ~08:25 (face families were done,
# vgen4 stopped in mavv1; parts are resumable). ReDimNet extraction for the remaining voice sources, then the voice probes.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/chain_g.out
export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
LOG=tailor_v7/runs/extract_e6.log
echo "$(date '+%F %T') CHAIN_G2 START (resume)" >> $L
for s in mavv1 mavv2 mavv3 vox1test vox2test nym_aug_voices train_shift lists_devdry voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do
  nice -n 10 .venv/bin/python -m tailor.extract $s --pass vgen4 --workers 6 && nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_vgen4
  echo "$(date '+%F %T') vgen4 $s rc=$?" >> $LOG
done
echo "$(date '+%F %T') VGEN4 DONE" >> $LOG
bash tailor_v7/sweeps/e6_probes.sh voice
echo "$(date '+%F %T') CHAIN_G DONE" >> $L
