#!/usr/bin/env bash
# Restart the GPU queue in a new order at the next fold boundary (no fold lost): waits for a new "rc=" line, then kills
# chain.sh and the old queue.sh before its next python starts (any python started in the last 20 s is stopped too),
# then starts queue.sh with the given items.   usage: requeue.sh ITEM...
cd "$(dirname "$0")/.."
L=tailor_v15/queue.out
n0=$(grep -c "rc=" $L)
while [ "$(grep -c "rc=" $L)" = "$n0" ]; do sleep 2; done
pkill -f "tailor_v15/chain.sh"; pkill -f "bash tailor_v15/queue.sh"
sleep 1
for p in $(pgrep -f "tv2.run|run15.py"); do
  [ "$(ps -o etimes= -p $p | tr -d ' ')" -lt 20 ] && kill $p
done
sleep 3
echo "$(date '+%F %T') requeue: new order" >> $L
[ -n "$PRE" ] && { echo "$(date '+%F %T') requeue PRE: $PRE" >> $L; eval "$PRE"; }
exec tailor_v15/queue.sh "$@"
