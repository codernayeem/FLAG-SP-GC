#!/bin/sh
# usage: wait_pull.sh <slug> <outdir>  - wait for kernel, pull output, print filtered log
slug=$1; out=$2
until kaggle kernels status nayeem898/$slug 2>&1 | grep -qE "COMPLETE|ERROR|CANCEL"; do sleep 30; done
kaggle kernels status nayeem898/$slug
rm -rf "$out"; mkdir -p "$out"
PYTHONUTF8=1 kaggle kernels output nayeem898/$slug -p "$out" >/dev/null 2>&1
PYTHONUTF8=1 python -c "
import json,sys
for l in json.load(open(sys.argv[1],encoding='utf-8')):
    d=l['data']
    if 'it/s' in d or 'Warning' in d or 'MB/s' in d or 'warn(' in d: continue
    print(d,end='')
" "$out/$slug.log" | tail -60
cat "$out"/out/checks.json 2>/dev/null
