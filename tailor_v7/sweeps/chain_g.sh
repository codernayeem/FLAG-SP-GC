#!/usr/bin/env bash
# tailor_v7 (2026-10-26): face families first (the face probes passed), then the rest of the ReDimNet extraction and
# the voice probes. One GPU process at a time.
cd "$(dirname "$0")/../.."
L=tailor_v7/runs/chain_g.out
bash tailor_v7/sweeps/f_g.sh g_pe "pe_core_l14" >> $L 2>&1
bash tailor_v7/sweeps/f_g.sh g_pemc "pe_core_l14, metaclip2_vith14" >> $L 2>&1
echo "$(date '+%F %T') FACE FAMILIES DONE" >> $L
export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
LOG=tailor_v7/runs/extract_e6.log
for s in challenge mavv1 mavv2 mavv3 vox1test vox2test nym_aug_voices train_shift lists_devdry voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do
  nice -n 10 .venv/bin/python -m tailor.extract $s --pass vgen4 --workers 6 && nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_vgen4
  echo "$(date '+%F %T') vgen4 $s rc=$?" >> $LOG
done
echo "$(date '+%F %T') VGEN4 DONE" >> $LOG
bash tailor_v7/sweeps/e6_probes.sh voice
echo "$(date '+%F %T') CHAIN_G DONE" >> $L
