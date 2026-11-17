#!/usr/bin/env bash
# 11-17 PLAN_V: copy ML27's validation outputs (tailor_data/work/v15/val: dev/cv/v2 sims, rerun eval heads) here.
cd "$(dirname "$0")/../.."
timeout 1800 rsync -a --exclude trials/ kminds-pc-1:.cache/.k27/tailor_data/work/v15/val/ tailor_data/work/v15/val/
