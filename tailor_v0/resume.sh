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
if ! pgrep -f "^\.venv/bin/python -m tailor\.run_all" >/dev/null; then
  setsid nohup .venv/bin/python -m tailor.run_all >> tailor_data/logs/run_all.stdout 2>&1 < /dev/null &
  echo "run_all resumed"
fi
# keep the Claude project memory's status block current (every 10 min)
MEM="$HOME/.claude/projects/-home-vscode-FLAG-SP-GC/memory/tailor-embedding-extraction.md"
if [ -f "$MEM" ] && ! pgrep -f "^\.venv/bin/python -m tailor\.status" >/dev/null; then
  setsid nohup .venv/bin/python -m tailor.status --memory "$MEM" --loop 600 >> tailor_data/logs/status.stdout 2>&1 < /dev/null &
  echo "status updater started"
fi
# YouTube-side fetches (VoxCeleb1 test faces, VoxBlink2); resumable
if ! pgrep -f "^bash tailor_v0/youtube_jobs\.sh" >/dev/null && ! pgrep -f "^\.venv/bin/python -m tailor\.youtube" >/dev/null; then
  setsid nohup bash tailor_v0/youtube_jobs.sh >> tailor_data/logs/youtube_jobs.stdout 2>&1 < /dev/null &
  echo "youtube jobs resumed"
fi
