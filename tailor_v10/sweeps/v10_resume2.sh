#!/usr/bin/env bash
# After a power cut (2026-11-03 chain): restart v10_gg (skips finished runs), then v10_s2g (waits for v10_gg;
# skips finished extraction sources and runs). Usage: setsid nohup bash tailor_v10/sweeps/v10_resume2.sh > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
grep -qE "v10_gg (DONE|STOPPED)" tailor_v10/runs/v10_gg.out 2>/dev/null || setsid nohup bash tailor_v10/sweeps/v10_gg.sh > /dev/null 2>&1 < /dev/null &
grep -qE "v10_s2g (DONE|STOPPED)" tailor_v10/runs/v10_s2g.out 2>/dev/null || setsid nohup bash tailor_v10/sweeps/v10_s2g.sh > /dev/null 2>&1 < /dev/null &
