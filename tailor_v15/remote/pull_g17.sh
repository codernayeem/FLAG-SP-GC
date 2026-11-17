#!/usr/bin/env bash
# 11-17: every 60 s copy ML27's finished greedy retrains (chain_g17r, r2, r3) here: snaps, heads, run dirs (*_g<seed>_full).
# A retrain counts as finished once its weight file exists remotely; local chain_g17 then skips it.
cd "$(dirname "$0")/../.."
R=kminds-pc-1:.cache/.k27; LOG=tailor_v15/remote/pull_g17.out
while true; do
  done_=$(timeout 30 ssh kminds-pc-1 "grep -c 'chain_g17r3 ALLDONE' ~/.cache/.k27/tailor_v15/queue_r.out" 2>/dev/null)
  for n in $(timeout 30 ssh kminds-pc-1 "cd ~/.cache/.k27/tailor_data/work/v15/snaps && ls -d *_g*_full 2>/dev/null"); do
    timeout 300 rsync -a $R/tailor_data/work/v15/heads/$n/ tailor_data/work/v15/heads/$n/ \
      && for d in $(timeout 30 ssh kminds-pc-1 "cd ~/.cache/.k27/tailor_v7/x8/v15/runs && ls -d *_$n"); do
           timeout 300 rsync -a $R/tailor_v7/x8/v15/runs/$d/ tailor_v7/x8/v15/runs/$d/; done \
      && timeout 300 rsync -a $R/tailor_data/work/v15/snaps/$n/ tailor_data/work/v15/snaps/$n/ \
      || echo "$(date '+%F %T') pull failed $n" >> $LOG
  done
  [ "${done_:-0}" -ge 1 ] && { echo "$(date '+%F %T') pull_g17 r3 done" >> $LOG; exit 0; }
  sleep 60
done
