#!/usr/bin/env bash
# USER 2026-11-16 00:20: nothing may run 08:00-17:00 on 2026-11-16 (PC used by someone else). Hard stop at 07:50.
t=$(date -d "2026-11-16 07:50" +%s); n=$(date +%s); [ $t -gt $n ] && sleep $((t - n))
for p in "tailor_v15/chain_" "tailor_v15/run15.py" "tailor_v15/freeze15" "tailor_v15/train_full.sh" "until grep -q"; do
  pgrep -f "$p" | grep -v "^$$\$" | xargs -r kill
done
echo "$(date '+%F %T') stop_0750: killed remaining tailor_v15 jobs (PC hold 08:00-17:00)" >> tailor_v15/queue.out
