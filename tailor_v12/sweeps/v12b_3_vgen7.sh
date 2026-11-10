#!/usr/bin/env bash
# tailor_v12 step 3 (2026-11-10, USER "go now. but have some sort of limit that it does not cross 8 am. And can resume"):
# pass vgen7 (audeering emotion model, audemo_l6 / audemo_l12) on every voice source, then finalize_vgen7 per source.
# HARD DEADLINE: no job runs past $DEADLINE (default 07:50 today); a running source is stopped with SIGINT, then KILL
# 60 s later. RESUMABLE: re-run the same command; finished parts (DONE marker, fsync'd) are skipped, a source counts
# as done once its finalize ran (marker tailor_data/features/<src>/.vgen7_done).
# usage: DEADLINE="2026-11-10 07:50" tailor_v12/sweeps/v12b_3_vgen7.sh      log tailor_v12/runs/v12b_3_vgen7.out
cd "$(dirname "$0")/../.."
L=tailor_v12/runs/v12b_3_vgen7.out
DEADLINE=${DEADLINE:-"$(date +%F) 07:50"}
END=$(date -d "$DEADLINE" +%s) || exit 1
SRC="challenge mavv1 mavv2 voxblink2 vox2test vox1test nym_aug_voices train_shift vox2dev_1 vox2dev_2 vox2dev_3 vox2dev_4 vox2dev_5 vox2dev_6 mavv3 lists_devdry"
PY="nice -n 10 .venv/bin/python"
export PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1
echo "$(date '+%F %T') vgen7 start, deadline $DEADLINE (C: free $(df -BG --output=avail /mnt/c | tail -1))" >> $L
left() { echo $(( END - $(date +%s) )); }
for s in $SRC; do
  [ -f tailor_data/features/$s/.vgen7_done ] && { echo "$(date '+%F %T') skip $s (done)" >> $L; continue; }
  [ -d tailor_data/features/$s ] || { echo "$(date '+%F %T') skip $s (no such source)" >> $L; continue; }
  t=$(left); [ $t -gt 120 ] || { echo "$(date '+%F %T') DEADLINE reached before $s: stopped, resume later" >> $L; exit 0; }
  echo "$(date '+%F %T') $s vgen7 (time left ${t}s)" >> $L
  timeout -s INT -k 60 $t $PY -m tailor.extract $s --pass vgen7 --workers 6 >> $L 2>&1
  rc=$?
  if [ $rc = 124 ] || [ $rc = 130 ] || [ $rc = 137 ]; then
    echo "$(date '+%F %T') DEADLINE: $s stopped (rc $rc), finished parts kept, resume later" >> $L; exit 0
  fi
  [ $rc = 0 ] || { echo "$(date '+%F %T') $s vgen7 FAILED rc=$rc" >> $L; exit 1; }
  t=$(left); [ $t -gt 60 ] || { echo "$(date '+%F %T') DEADLINE before finalize of $s, resume later" >> $L; exit 0; }
  timeout -s INT -k 60 $t $PY -m tailor.extract $s --pass finalize_vgen7 >> $L 2>&1
  rc=$?
  [ $rc = 0 ] || { echo "$(date '+%F %T') $s finalize stopped/failed rc=$rc (re-run resumes)" >> $L; exit 0; }
  touch tailor_data/features/$s/.vgen7_done
  echo "$(date '+%F %T') $s DONE" >> $L
done
echo "$(date '+%F %T') vgen7 ALLDONE" >> $L
