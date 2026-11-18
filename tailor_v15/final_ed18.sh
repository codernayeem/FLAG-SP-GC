#!/usr/bin/env bash
cd "$(dirname "$0")/.."
until grep -q "chain_s18 ALLDONE" tailor_v15/queue.out && grep -q "pull_s18 done" tailor_v15/remote/pull_s18.out 2>/dev/null && grep -q "pull_d18 done" tailor_v15/remote/pull_d18.out 2>/dev/null; do sleep 30; done
cd tailor_v15/p0 && export TV_ROOT=tailor_v7 CUDA_VISIBLE_DEVICES= PYTHONPATH=..:../../tailor_v13:../../tailor_v13/compliant:../../tailor_v1:../../tailor_v2:../../tailor_v0:../../src && nice ../../.venv/bin/python evdev18.py 2>&1 | grep -v Warn
