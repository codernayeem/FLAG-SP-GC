"""Dataset counts for report_v0 under the p027 rows snapshot (training rows, CV hold-out, dev lists; no labels).
CUDA_VISIBLE_DEVICES="" TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src .venv/bin/python report_v0/data_stats.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
from errors import P027  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

with snapshot(member_snapshot(P027)):
    fr, vr = D.rows_table("face"), D.rows_table("voice")
    held = SP.holdout_ids(0)
    trials = SP.build_trials(held, 0)
    g = D.identity_gender()
    pairs = D.dev_pairs()
print("face cols", list(fr.columns)); print("voice cols", list(vr.columns))
sa = set((D.REPO / "tailor_data/work/idsets/vox2dev_southasia.txt").read_text().split())
savb = set((D.REPO / "tailor_data/work/idsets/vb2_southasia_s2.txt").read_text().split())
rows = []
for src in sorted(set(fr.source) | set(vr.source)):
    f, v = fr[fr.source == src], vr[vr.source == src]
    ids = set(f.identity) | set(v.identity)
    rows.append({"source": src, "ids": len(ids), "m": sum(g.get(i) == "m" for i in ids), "f": sum(g.get(i) == "f" for i in ids),
                 "faces": len(f), "faces_aug": int(f.aug.sum()), "voices": len(v), "voices_aug": int(v.aug.sum()),
                 "voices_nonEN": int((~v.english).sum()) if "english" in v else -1,
                 "held": len(ids & held), "sa": len(ids & sa), "savb": len(ids & savb)})
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.to_string(index=False))
print("total ids", len(set(fr.identity) | set(vr.identity)), "faces", len(fr), "voices", len(vr), "held", len(held))
c = pd.Series(trials.cell).value_counts().sort_index()
print("CV cells (trials):"); print(c.to_string())
print("dev lists:"); print(pairs.groupby(["track", "lang"]).agg(pairs=("face_sha1", "size"), faces=("face_sha1", "nunique"), voices=("voice_sha1", "nunique")).to_string())
