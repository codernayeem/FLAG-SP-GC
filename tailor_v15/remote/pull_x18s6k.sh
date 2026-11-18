#!/usr/bin/env bash
# 11-18: every 5 min copy ML27's x18 grid heads (eval sims) and run configs here; exits after chain_x18s6kr ALLDONE.
cd "$(dirname "$0")/../.."
R=kminds-pc-1:.cache/.k27; LOG=tailor_v15/remote/pull_x18s6k.out
while true; do
  done_=$(timeout 30 ssh kminds-pc-1 "grep -c 'chain_x18s6kr ALLDONE' ~/.cache/.k27/tailor_v15/queue_r.out" 2>/dev/null)
  timeout 600 rsync -a --include='*x18_*/***' --exclude='*' $R/tailor_data/work/v15/heads/ tailor_data/work/v15/heads/ || echo "$(date '+%F %T') heads pull failed" >> $LOG
  timeout 600 rsync -a --include='*x18_*/' --include='*x18_*/config.yaml' --exclude='*' $R/tailor_v7/x8/v15/runs/ tailor_v7/x8/v15/runs/ || echo "$(date '+%F %T') cfg pull failed" >> $LOG
  [ "${done_:-0}" -ge 1 ] && { echo "$(date '+%F %T') pull_x18s6k done" >> $LOG; exit 0; }
  sleep 300
done
