#!/usr/bin/env bash
# 19:15 11-14 (USER: "move out some older runs to like F. and symlinks"): tailor_v7/runs run dirs dated before
# 2026-11-11 -> /mnt/f/FLAG27_overflow/tailor_v7_runs/, a symlink left at each original path. Per dir: copy, compare
# file count + total bytes, then remove the local copy and link. Manifest: tailor_v15/moved_to_f.txt. Log: move_to_f.out
cd "$(dirname "$0")/.."
DST=/mnt/f/FLAG27_overflow/tailor_v7_runs
M=tailor_v15/moved_to_f.txt
mkdir -p $DST
for d in tailor_v7/runs/202610* tailor_v7/runs/2026110* tailor_v7/runs/20261110*; do
  [ -d "$d" ] && [ ! -L "$d" ] || continue
  b=$(basename $d)
  nice -n 15 cp -r "$d" "$DST/$b.part" || { echo "COPY FAILED $b"; exit 1; }
  n1=$(find "$d" -type f | wc -l); s1=$(find "$d" -type f -printf '%s\n' | awk '{t+=$1} END{print t+0}')
  n2=$(find "$DST/$b.part" -type f | wc -l); s2=$(find "$DST/$b.part" -type f -printf '%s\n' | awk '{t+=$1} END{print t+0}')
  [ "$n1" = "$n2" ] && [ "$s1" = "$s2" ] || { echo "VERIFY FAILED $b ($n1/$n2 files, $s1/$s2 bytes)"; exit 1; }
  mv "$DST/$b.part" "$DST/$b" && rm -rf "$d" && ln -s "$DST/$b" "$d" && echo "$b $n1 $s1" >> $M
done
echo "$(date '+%F %T') MOVE DONE $(wc -l < $M) dirs"
