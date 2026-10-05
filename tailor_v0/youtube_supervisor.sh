#!/usr/bin/env bash
# VoxBlink2 fetch supervisor (user request 2026-10-02: finish the YouTube clips without getting stuck).
# Rounds of 1,500 new utterances (exit 4 = more remain), each followed by embedding.
# Starts after the VoxCeleb2 dev embeddings finish. Per-video failures (private, age-gated, removed)
# are skipped by tailor.youtube; a session-wide bot check ends a round with exit code 3, then this
# script embeds what was fetched, waits (1 h, doubling to 6 h; reset after a productive round) and
# resumes where it stopped. No cookies, no proxies: YouTube's limits are waited out, never bypassed.
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
PY=.venv/bin/python
LOG=tailor_data/logs/youtube_supervisor.log
until grep -q "vox2dev_6: done" tailor_data/logs/run_all.log; do sleep 300; done
backoff=3600
while true; do
  t0=$(date +%s)
  echo "$(date '+%F %T') round start" >> $LOG
  # short rounds (1,500 new utterances, about an hour) so a shutdown never leaves much unembedded
  $PY -m tailor.youtube voxblink2 --workers 1 --english 0 --max-new 1500; rc=$?
  $PY -m tailor.youtube voxblink2 --finalize
  # embed everything fetched so far (parts skip finished clips)
  $PY -c "
import json, pathlib
p = pathlib.Path('tailor_data/features/voxblink2/extract_report.json')
if p.exists():
    r = json.loads(p.read_text()); r['complete'] = False; p.write_text(json.dumps(r, indent=1))
"
  $PY -m tailor.run_all --sources voxblink2 >> tailor_data/logs/run_all.stdout 2>&1
  echo "$(date '+%F %T') round end rc=$rc" >> $LOG
  [ "$rc" -eq 0 ] && { echo "$(date '+%F %T') all candidates processed" >> $LOG; break; }
  [ "$rc" -eq 4 ] && { backoff=3600; continue; }   # batch done, more to fetch: next round now
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && backoff=3600   # productive round: reset the wait
  echo "$(date '+%F %T') YouTube stopped the round; waiting ${backoff}s" >> $LOG
  sleep $backoff
  backoff=$(( backoff * 2 > 21600 ? 21600 : backoff * 2 ))
done
