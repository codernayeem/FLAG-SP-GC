#!/usr/bin/env bash
# 11-18: every 3 min copy ML27's trimmed fold-rerun V2 sims (val/*vsx18_*) here; exits after chain_s18r ALLDONE.
cd "$(dirname "$0")/../.."
LOG=tailor_v15/remote/pull_s18.out
while true; do
  d=$(timeout 30 ssh kminds-pc-1 "grep -c 'chain_s18r ALLDONE' ~/.cache/.k27/tailor_v15/queue_r.out" 2>/dev/null)
  timeout 600 rsync -a --include='*vsx18_*/***' --exclude='*' kminds-pc-1:.cache/.k27/tailor_data/work/v15/val/ tailor_data/work/v15/val/
  timeout 600 rsync -a --include="*vsx18_*/***" --exclude="*" kminds-pc-1:.cache/.k27/tailor_data/work/v15/val/heads/ tailor_data/work/v15/val/heads/ || echo "$(date '+%F %T') pull failed" >> $LOG
  [ "${d:-0}" -ge 1 ] && { echo "$(date '+%F %T') pull_s18 done" >> $LOG; exit 0; }
  sleep 180
done
