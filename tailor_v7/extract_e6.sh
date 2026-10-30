#!/usr/bin/env bash
# tailor_v7 E6 (2026-10-25, USER GO): new encoders for every source, then E4-style probes. One GPU process at a time:
#   1. fgen3 (PE-Core L, DFN5B H, MetaCLIP2 worldwide H) for every face source (~5 h)
#   2. face probes (tailor_v7/sweeps/e6_probes.sh face)
#   3. vgen4 (ReDimNet M) for every voice source (~16 h, mostly reads from E:)
#   4. voice probes (e6_probes.sh voice)
# Resumable: parts skip done items. lists_devdry = the dev dry-run copy for tv2.evallists.
cd "$(dirname "$0")/.."
export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
LOG=tailor_v7/runs/extract_e6.log
run() {  # pass source
  nice -n 10 .venv/bin/python -m tailor.extract $2 --pass $1 --workers 6 && nice -n 10 .venv/bin/python -m tailor.extract $2 --pass finalize_$1
  echo "$(date '+%F %T') $1 $2 rc=$?" >> $LOG
}
for s in challenge mavv1 mavv2 mavv3 vox1test vox2test nym_aug_faces lists_devdry vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 voxblink2; do run fgen3 $s; done
echo "$(date '+%F %T') FGEN3 DONE" >> $LOG
bash tailor_v7/sweeps/e6_probes.sh face
for s in challenge mavv1 mavv2 mavv3 vox1test vox2test nym_aug_voices train_shift lists_devdry voxblink2 vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6; do run vgen4 $s; done
echo "$(date '+%F %T') VGEN4 DONE" >> $LOG
bash tailor_v7/sweeps/e6_probes.sh voice
echo "$(date '+%F %T') ALL DONE" >> $LOG
