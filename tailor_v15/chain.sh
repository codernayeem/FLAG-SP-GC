#!/usr/bin/env bash
# wait for the running queue (pid $1) to exit, then run queue.sh again over all families.tsv rows (trained ones skip)
cd "$(dirname "$0")/.."
while kill -0 $1 2>/dev/null; do sleep 60; done
exec tailor_v15/queue.sh
