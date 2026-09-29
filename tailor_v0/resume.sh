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
