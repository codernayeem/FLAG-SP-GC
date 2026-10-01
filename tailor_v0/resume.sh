#!/usr/bin/env bash
# Resume downloads and extraction after a restart (both are resumable and skip finished work).
#   bash tailor_v0/resume.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p tailor_data/logs
if ! pgrep -f "^\.venv/bin/python -m tailor\.download" >/dev/null; then
  setsid nohup .venv/bin/python -m tailor.download >> tailor_data/logs/download.stdout 2>&1 < /dev/null &
  echo "download resumed"
fi
# after the VoxCeleb2 dev embeddings are done, only youtube_supervisor.sh runs extraction (voxblink2)
if ! pgrep -f "^\.venv/bin/python -m tailor\.run_all" >/dev/null && \
   ! grep -q "vox2dev_6: done" tailor_data/logs/run_all.log 2>/dev/null; then
  setsid nohup .venv/bin/python -m tailor.run_all >> tailor_data/logs/run_all.stdout 2>&1 < /dev/null &
  echo "run_all resumed"
fi
# keep the Claude project memory's status block current (every 10 min)
MEM="$HOME/.claude/projects/-home-vscode-FLAG-SP-GC/memory/tailor-embedding-extraction.md"
if [ -f "$MEM" ] && ! pgrep -f "^\.venv/bin/python -m tailor\.status" >/dev/null; then
  setsid nohup .venv/bin/python -m tailor.status --memory "$MEM" --loop 600 >> tailor_data/logs/status.stdout 2>&1 < /dev/null &
  echo "status updater started"
fi
# YouTube-side fetches stopped by user decision (2026-10-01: VoxBlink2 halted at 482 clips after a
# YouTube sign-in check; VoxCeleb1 test complete). Start manually: bash tailor_v0/youtube_jobs.sh
# VoxBlink2 fetch supervisor (waits for VoxCeleb2 dev embeddings, then fetches with backoff)
if ! pgrep -f "^bash tailor_v0/youtube_supervisor\.sh" >/dev/null && \
   ! grep -q "all candidates processed" tailor_data/logs/youtube_supervisor.log 2>/dev/null; then
  setsid nohup bash tailor_v0/youtube_supervisor.sh >> tailor_data/logs/youtube_supervisor.stdout 2>&1 < /dev/null &
  echo "youtube supervisor started"
fi
