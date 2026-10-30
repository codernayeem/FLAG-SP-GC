"""VoxBlink2 snapshot for a retrain: finalized row counts and the South Asian VoxBlink2 id list.

python tailor_v4/snapshot.py            # status only: rows, South Asian speakers and clips (embedded vs fetched)
python tailor_v4/snapshot.py s2         # also write tailor_data/work/idsets/vb2_southasia_s2.txt

Use it between supervisor rounds (after `finalize`), so the counts hold a complete round. South Asian = VoxBlink2
language folders hi ur ta te ml mr gu pa ne si kn sd (as p017-p019; Bengali is never fetched). An id is listed only
if it has both a face and a voice row. Pass the printed counts as `rows_snapshot={voxblink2: {voice: V, face: F}}`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FEAT = REPO / "tailor_data" / "features" / "voxblink2"
RAW = REPO / "tailor_data" / "raw" / "youtube" / "voxblink2"
IDSETS = REPO / "tailor_data" / "work" / "idsets"
SA = "hi ur ta te ml mr gu pa ne si kn sd".split()


def main() -> None:
    f = pd.read_parquet(FEAT / "items_face.parquet")
    v = pd.read_parquet(FEAT / "items_voice.parquet")
    fs, vs = f[f.lang_folder.isin(SA)], v[v.lang_folder.isin(SA)]
    ids = sorted(set(fs.identity) & set(vs.identity))
    fetched = [s for lang in SA if (RAW / lang).is_dir() for s in (RAW / lang).iterdir()]
    wavs = sum(1 for s in fetched for _ in s.glob("*.wav"))
    # tv2 cuts the de-duplicated rows_table (one row per sha1), not the item files (2026-10-25 fix: item counts
    # were printed before, which reach rows of the next fetch round)
    print(f"rows_snapshot={{voxblink2: {{voice: {v.sha1.nunique()}, face: {f.sha1.nunique()}}}}}"
          f"  (items: {len(v)} voice, {len(f)} face)")
    print(f"South Asian VoxBlink2: {len(ids)} ids embedded ({len(vs)} voice rows, "
          f"{len(vs) / max(len(ids), 1):.2f} per id); fetched {len(fetched)} speakers, {wavs} clips")
    if len(sys.argv) > 1:
        out = IDSETS / f"vb2_southasia_{sys.argv[1]}.txt"
        if out.exists():
            raise FileExistsError(f"{out} exists; id sets are write-once (systems copy them)")
        out.write_text("\n".join(ids) + "\n")
        print(f"wrote {out.relative_to(REPO)} ({len(ids)} ids)")


if __name__ == "__main__":
    main()
