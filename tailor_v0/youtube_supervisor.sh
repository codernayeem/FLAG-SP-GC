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
export PYTHONPATH=tailor_v0 PYTHONUNBUFFERED=1
backoff=3600
while true; do
  t0=$(date +%s)
  echo "$(date '+%F %T') round start" >> $LOG
  # short rounds (1,500 new utterances, about an hour) so a shutdown never leaves much unembedded
  # 2026-10-08 (tailor_v2 scaling curve: more identities pay): at most 3 utterances per speaker, new speakers first
  # 2026-10-09 (region test: South Asian speakers help the FLAG lists most): South Asian languages first, no Bengali;
  # cap 6 per speaker (still breadth-first: 2 per speaker per pass; oversampled South Asian ids need more clips)
  # 2026-10-09 12:25 (user: speed up for tailor_v4): 2 clips for EVERY South Asian speaker before any 3rd clip, 2 workers
  # (the Resolver keeps its 1-2.5 s spacing between URL resolutions across workers; bot checks still end the round)
  # 2026-10-11 (user: pull other languages too; South Asian breadth pass done): every non-Bengali language, round-robin
  # over languages, 2 clips per speaker (identity breadth; language balance for the tailor_v5 region study)
  $PY -m tailor.youtube voxblink2 --workers 2 --english 0 --max-new 1500 --max-per-speaker 2; rc=$?
  $PY -m tailor.youtube voxblink2 --finalize
  # embed everything fetched so far with every pass (parts skip finished clips); never next to fine-tuning or eval extraction
  while pgrep -f "tv2\.(ft_|evallists)" > /dev/null; do sleep 120; done  # 2026-10-09: head runs (2-3 GB GPU) may share the GPU
  for w in voice vattr face fattr fgen fgen2 vgen vgen3; do  # vgen3 (2026-10-12): VoxBlink2 WeSpeaker encoders
    $PY -m tailor.extract voxblink2 --pass $w --workers 6 >> tailor_data/logs/voxblink2_$w.out 2>&1
  done
  for f in finalize finalize_fgen finalize_fgen2 finalize_vgen finalize_vgen3; do
    $PY -m tailor.extract voxblink2 --pass $f >> tailor_data/logs/voxblink2_$f.out 2>&1
  done
  echo "$(date '+%F %T') round end rc=$rc" >> $LOG
  [ "$rc" -eq 0 ] && { echo "$(date '+%F %T') all candidates processed" >> $LOG; break; }
  [ "$rc" -eq 4 ] && { backoff=3600; continue; }   # batch done, more to fetch: next round now
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && backoff=3600   # productive round: reset the wait
  echo "$(date '+%F %T') YouTube stopped the round; waiting ${backoff}s" >> $LOG
  sleep $backoff
  backoff=$(( backoff * 2 > 21600 ? 21600 : backoff * 2 ))
done
