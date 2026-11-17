#!/usr/bin/env bash
# 11-17: sync code, then start a chain detached on the second PC. usage: start.sh chain_r1.sh
cd "$(dirname "$0")/../.."
bash tailor_v15/remote/sync_up.sh code
ssh kminds-pc-1 "cd ~/.cache/.k27 && setsid nohup bash tailor_v15/$1 > /dev/null 2>&1 < /dev/null & echo started $1"
