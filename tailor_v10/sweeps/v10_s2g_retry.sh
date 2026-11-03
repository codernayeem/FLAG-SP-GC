#!/usr/bin/env bash
# 2026-11-03: fgen6 had 34 (vox2test) + 3 (mavv1) transient "OSError: [Errno 12] Cannot allocate memory" read errors;
# members then failed (vox2test/siglip2_g16: 34 sha1 missing). Redo only those items, refinalize, resume v10_s2g.
cd "$(dirname "$0")/../.."
L=tailor_v10/runs/v10_s2g.out
X=tailor_v10/runs/extract_fgen6.log
for s in vox2test mavv1; do
  PYTHONPATH=tailor_v0:src PYTHONUNBUFFERED=1 nice -n 10 .venv/bin/python -m tailor.extract $s --pass fgen6 --workers 2 --retry-errors >> $X 2>&1 \
    && PYTHONPATH=tailor_v0:src nice -n 10 .venv/bin/python -m tailor.extract $s --pass finalize_fgen6 >> $X 2>&1
  rc=$?; echo "$(date '+%F %T') fgen6 retry $s rc=$rc" >> $L
  [ $rc = 0 ] || { echo "$(date '+%F %T') v10_s2g STOPPED (retry failed)" >> $L; exit 1; }
done
exec bash tailor_v10/sweeps/v10_s2g.sh
