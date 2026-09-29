#!/usr/bin/env bash
# Watch for up to $1 seconds (default 570): every 60 s make sure the jobs run (resume.sh restarts
# any that died), then print a short status. Used by the assistant to keep long runs going.
cd "$(dirname "$0")/.."
end=$(( $(date +%s) + ${1:-570} ))
while [ "$(date +%s)" -lt "$end" ]; do
  if ! grep -q "run_all: all sources complete" <(grep -A0 "" tailor_data/logs/run_all.log | tail -1); then
    out=$(bash tailor_v0/resume.sh)
    [ -n "$out" ] && echo "$(date +%H:%M) restarted: $out"
  fi
  if grep -q -E "Traceback|RuntimeError" <(tail -30 tailor_data/logs/run_all.stdout 2>/dev/null); then
    echo "ERROR in run_all.stdout"; tail -15 tailor_data/logs/run_all.stdout; break
  fi
  sleep 60
done
.venv/bin/python -m tailor.status | grep -v -E "^- DONE|QUEUED|WAITING"
