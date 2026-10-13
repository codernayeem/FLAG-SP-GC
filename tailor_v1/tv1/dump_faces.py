"""Dump every trainable face row as the 224x224 loose RGB image (`r224`, the input of the fgen encoders),
JPEG-encoded (quality 95), for backbone fine-tuning. Rows follow `data.rows_table("face")`.

python -m tv1.dump_faces [--workers 8]

Output (tailor_data/images/): faces_r224.blob (concatenated JPEG bytes, append-only) and
faces_r224_index.parquet (row, offset, length). Resumable: rows already in the index are skipped.
Decoding reuses tailor.extract.load_item, so the pixels are those the fgen pass embedded (before JPEG).
A first attempt with a 104 GB uint8 memmap thrashed the page cache (15 GB RAM); this layout streams.
"""

from __future__ import annotations

import argparse
import io
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from tv1 import data as D

OUT = D.REPO / "tailor_data" / "images"
BLOB = OUT / "faces_r224.blob"
INDEX = OUT / "faces_r224_index.parquet"
QUALITY = 95


def jobs() -> pd.DataFrame:
    """rows_table('face') order -> manifest row of one representative uid per (source, sha1)."""
    rt = D.rows_table("face")
    out = []
    for source, sub in rt.groupby("source", sort=False):
        root = D.FEAT / source
        items = pd.read_parquet(root / "items_face.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        man = pd.read_parquet(root / "manifest.parquet").set_index("uid")
        uid = items.set_index("sha1").uid.reindex(sub.sha1.to_numpy())
        if uid.isna().any():
            raise KeyError(f"{source}: {uid.isna().sum()} face rows without an item")
        m = man.loc[uid.to_numpy()].reset_index()
        m["sha1"] = sub.sha1.to_numpy()
        m["row"] = sub.index.to_numpy()
        m["source"] = source
        out.append(m)
    return pd.concat(out, ignore_index=True)


def encode(r224: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(r224).save(buf, format="JPEG", quality=QUALITY)
    return buf.getvalue()


def _load(row: dict):
    from tailor.extract import load_item

    out = load_item((row, "fgen"))
    if out.get("error") or "face" not in out:
        return row["row"], None, out.get("error", "no face")
    return row["row"], encode(out["face"]["r224"]), ""


def read_index() -> pd.DataFrame:
    return pd.read_parquet(INDEX) if INDEX.exists() else pd.DataFrame({"row": [], "offset": [], "length": []}, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sources", nargs="*", help="restrict to these sources (smoke tests); default all")
    a = ap.parse_args()
    from tailor.extract import _init_worker

    J = jobs()
    OUT.mkdir(parents=True, exist_ok=True)
    idx = read_index()
    # the blob may hold bytes past the last saved index entry (crash between write and index save): truncate
    end = int((idx.offset + idx.length).max()) if len(idx) else 0
    with open(BLOB, "ab") as fh:
        fh.truncate(end)
    todo = J[~J.row.isin(set(idx.row))]
    if a.sources:
        todo = todo[todo.source.isin(a.sources)]
    print(f"{len(J)} rows, {len(idx)} done, {len(todo)} to do", flush=True)
    cols = ["uid", "modality", "loader", "ref", "container", "sha1", "external", "row"]
    rows = todo[cols].to_dict("records")
    t0, k, errors, new = time.time(), 0, [], []
    with open(BLOB, "ab") as fh, mp.get_context("spawn").Pool(a.workers, initializer=_init_worker) as pool:
        for r, jpg, err in pool.imap_unordered(_load, rows, chunksize=16):
            k += 1
            if jpg is None:
                errors.append((r, err))
            else:
                new.append((r, end, len(jpg)))
                fh.write(jpg)
                end += len(jpg)
            if k % 20000 == 0 or k == len(rows):
                fh.flush()
                idx = pd.concat([idx, pd.DataFrame(new, columns=["row", "offset", "length"])], ignore_index=True)
                idx.to_parquet(INDEX, index=False)
                new = []
                rate = k / (time.time() - t0)
                print(f"{k}/{len(rows)} {rate:.0f}/s eta {(len(rows) - k) / rate / 3600:.2f} h "
                      f"blob {end / 2**30:.1f} GB errors {len(errors)}", flush=True)
    print(f"DUMP DONE {len(idx)}/{len(J)} errors {len(errors)} {errors[:5]}", flush=True)


class Faces:
    """Random access to the dumped JPEGs: faces.get(rows) -> uint8 (n, 224, 224, 3)."""

    def __init__(self):
        idx = read_index()
        n = len(D.rows_table("face"))
        self.offset = np.full(n, -1, np.int64)
        self.length = np.zeros(n, np.int64)
        self.offset[idx.row.to_numpy()] = idx.offset.to_numpy()
        self.length[idx.row.to_numpy()] = idx.length.to_numpy()
        self.blob = np.memmap(BLOB, dtype=np.uint8, mode="r")

    def has(self, rows: np.ndarray) -> np.ndarray:
        return self.offset[rows] >= 0

    def jpeg(self, row: int) -> bytes:
        o = self.offset[row]
        return self.blob[o : o + self.length[row]].tobytes()


if __name__ == "__main__":
    main()
