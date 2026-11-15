#!/usr/bin/env bash
# tailor_v15 GPU queue: rows of families.tsv (or the listed "BASE:name" items) in order, folds 1-4, 3 seeds.
# Runs live under TV_ROOT=tailor_v7/x8/v15 (git-ignored); no committed file is written. Resumable: trained runs skip.
# usage: tailor_v15/queue.sh [M:fam S:fam ...]      log tailor_v15/queue.out
# RUNNER (default tv2.run) may be "tailor_v15/run15.py" for rows that need v15 code (patches loaded first).
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
export TV_ROOT=tailor_v7/x8/v15
mkdir -p $TV_ROOT/runs
PY="nice -n 5 .venv/bin/python"
base_name() { case $1 in M) echo p2r1_mlp_sg_al618;; S) echo p2r1_sg_al618;; *) echo $1;; esac; }
items=("$@")
if [ ${#items[@]} = 0 ]; then mapfile -t items < <(grep -v '^#' tailor_v15/families.tsv | awk -F'\t' 'NF>=4{print $2":"$1}'); fi
echo "$(date '+%F %T') queue start: ${items[*]}" >> $L
for it in "${items[@]}"; do
  b=${it%%:*}; f=${it#*:}
  line=$(grep -v '^#' tailor_v15/families.tsv | awk -F'\t' -v n="$f" -v b="$b" '$1==n && $2==b')
  [ -n "$line" ] || { echo "$(date '+%F %T') unknown $it" >> $L; exit 1; }
  sets=$(echo "$line" | cut -f4); runner=$(echo "$line" | cut -f5)
  B=$(base_name $b)
  d=$(ls -d tailor_v7/runs/*_${B}_k1 | tail -1)
  for k in 1 2 3 4; do
    n=${B}_${f}_k$k
    if compgen -G "$TV_ROOT/runs/*_$n/models/seed2.pt" > /dev/null || compgen -G "tailor_v7/runs/*_$n/models/seed2.pt" > /dev/null; then echo "$(date '+%F %T') skip $n" >> $L; continue; fi
    if [ "$runner" = v15 ]; then mod="tailor_v15/run15.py"; else mod="-m tv2.run"; fi
    PYTHONPATH=tailor_v15:tailor_v1:tailor_v2:tailor_v0:src PYTHONUNBUFFERED=1 \
      $PY $mod $d/config.yaml --name $n --set split_fold=$k $sets --no-est >> $L 2>&1
    rc=$?; echo "$(date '+%F %T') $n rc=$rc" >> $L
    [ $rc = 0 ] || { echo "$(date '+%F %T') queue STOPPED rc=$rc at $n" >> $L; exit 1; }
  done
  echo "$(date '+%F %T') $it DONE" >> $L
done
echo "$(date '+%F %T') queue ALLDONE" >> $L
