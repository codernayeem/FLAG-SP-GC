#!/usr/bin/env bash
# 11-17: pull the second PC's eval heads (small .npy) + its log back into the local head cache. Safe to run any time.
cd "$(dirname "$0")/../.."
rsync -a kminds-pc-1:.cache/.k27/tailor_data/work/v15/heads/ tailor_data/work/v15/heads/
rsync -a kminds-pc-1:.cache/.k27/tailor_v15/queue_r.out tailor_v15/remote/queue_r.out 2>/dev/null || true
grep -h "rc=\|ALLDONE\|STOPPED" tailor_v15/remote/queue_r.out 2>/dev/null | tail -3
