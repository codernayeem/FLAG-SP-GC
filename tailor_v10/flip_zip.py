"""tailor_v10 (2026-11-03): writes the p031 dev zip = p030 (16 members: 4 kinds x {g_peg, g_pemg} x 6 seeds) with
flip-averaged faces, from the `<member>_full_flipb` runs (flip_score.py --p029). First proves that the same writer
reproduces the uploaded p030 zip from the unflipped per-seed sims (max abs diff 1e-6).
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v1:tailor_v2:tailor_v0:src python tailor_v10/flip_zip.py
Output subs/tailor_v10_fam8_pg_s6_flip_full.zip (sha1 d66d97e4386361d3394058866f147ee577c99e40, CodaBench p031 15.97).
NOT a frozen system: tv2.system has no flip path yet (tailor_v11 PLAN step 0)."""
import zipfile
from pathlib import Path
import numpy as np, pandas as pd
import seeds as S, flip_eval as F
from tv1 import data as D, estimate as E
pairs = D.dev_pairs()
ms = [(k, v) for k in S.KINDS for v in ("g_peg", "g_pemg")]
def zread(p):
    z = zipfile.ZipFile(p); out = {}
    for n in sorted(z.namelist()):
        if n.endswith(".txt"):
            out[n] = np.array([float(l.split()[1]) for l in z.read(n).decode().split("\n") if l.strip()])
    return out
tmp = D.REPO / "tailor_v10" / "runs"
orig = np.mean([S.seeds(*m, True)["dev"].mean(0) for m in ms], 0)
a = zread(E.write_dev_zip(pd.Series(orig, index=pairs.index), pairs, tmp / "check_p030.zip"))
b = zread(D.REPO / "subs/tailor_v10_fam8_pg_s6_full.zip")
assert a.keys() == b.keys(), (a.keys(), b.keys())
print("reproduce p030 max abs diff:", max(np.abs(a[k] - b[k]).max() for k in a))
(tmp / "check_p030.zip").unlink()
flip = np.mean([F.flipped(*m, True)["dev"].mean(0) for m in ms], 0)
out = D.REPO / "subs/tailor_v10_fam8_pg_s6_flip_full.zip"
E.write_dev_zip(pd.Series(flip, index=pairs.index), pairs, out)
print("wrote", out)
