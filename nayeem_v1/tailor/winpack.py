"""Build `nsub20-tailor-win`: per-segment voice embeddings (3 s windows) for training-time augmentation.

One stored zip per source: <src>__<enc>__win.npy (float16, unchanged from tailor_v0) and
<src>__<enc>__winsha.parquet (sha1 of each window row, same order). I/O only.
"""
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TV = REPO / "flag27_embeddings_tailor_v0" / "features"
OUT = Path(__file__).with_name("winzip")
SOURCES = ["challenge", "mavv1", "mavv3", "vox2test", "voxblink2"] + [f"vox2dev_{i}" for i in range(1, 7)]
ENCS = ["wespeaker_r293", "ecapa_sb"]

OUT.mkdir(exist_ok=True)
for s in SOURCES:
    with zipfile.ZipFile(OUT / f"win_{s}.zip", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for e in ENCS:
            d = TV / s / e
            z.write(d / "windows.npy", f"{s}__{e}__win.npy")
            tmp = OUT / f"{s}__{e}__winsha.parquet"
            pd.read_parquet(d / "windows.parquet").to_parquet(tmp)
            z.write(tmp, tmp.name)
            tmp.unlink()
    print(s, round((OUT / f"win_{s}.zip").stat().st_size / 1e9, 2), "GB", flush=True)
(OUT / "dataset-metadata.json").write_text(
    '{"title": "nsub20-tailor-win", "id": "nayeem898/nsub20-tailor-win", "licenses": [{"name": "other"}]}')
