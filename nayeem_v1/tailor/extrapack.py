"""Build `nsub20-tailor-extra`: more encoders for the tailor heads (adaface_ir101, arcface_r50, language-ID
embedding and probabilities; the LID model's 45 CommonLanguage languages exclude Bengali). I/O only.
One stored zip per source: <src>__<enc>__emb.npy + <src>__<enc>__idx.parquet."""
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TV = REPO / "flag27_embeddings_tailor_v0" / "features"
OUT = Path(__file__).with_name("extrazip")
SOURCES = ["challenge", "mavv1", "mavv3", "vox2test", "voxblink2", "vox1test"] + [f"vox2dev_{i}" for i in range(1, 7)]
ENCS = ["adaface_ir101", "arcface_r50", "commonlanguage_lid", "commonlanguage_lid_probs"]

OUT.mkdir(exist_ok=True)
for s in SOURCES:
    with zipfile.ZipFile(OUT / f"x_{s}.zip", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for e in ENCS:
            d = TV / s / e
            if not (d / "emb.npy").exists():
                print("  missing", s, e)
                continue
            z.write(d / "emb.npy", f"{s}__{e}__emb.npy")
            tmp = OUT / f"{s}__{e}__idx.parquet"
            pd.read_parquet(d / "index.parquet", columns=["sha1", "emb_row"]).to_parquet(tmp)
            z.write(tmp, tmp.name)
            tmp.unlink()
    print(s, round((OUT / f"x_{s}.zip").stat().st_size / 1e9, 2), "GB", flush=True)
(OUT / "dataset-metadata.json").write_text(
    '{"title": "nsub20-tailor-extra", "id": "nayeem898/nsub20-tailor-extra", "licenses": [{"name": "other"}]}')
