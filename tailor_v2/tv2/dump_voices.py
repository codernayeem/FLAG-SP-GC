"""Dump every trainable voice row as a WeSpeaker fbank of 4 s of speech, for voice-encoder fine-tuning (tv2.ft_voice).

python -m tv2.dump_voices [--workers 10] [--sources ...]

Per clip: decode (tailor.extract.load_item, the pixels/samples the extract passes saw), Silero VAD speech
(flag.features.voice.Vad, as the voice pass), kaldi fbank 80 x 10 ms WITHOUT mean normalisation, the centre 400
frames (shorter speech is tiled), float16. WeSpeaker's per-segment mean normalisation is applied to each crop at use
time (`cmn`). Output (tailor_data/voices/): fb400.blob (fixed 64,000-byte records, append-only) and fb400_index.parquet
(source, sha1, slot, frames = speech frames before tiling). Keyed by (source, sha1), not by bank row, because the
voxblink2 rows grow. Resumable: (source, sha1) already in the index are skipped.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
from tv1 import data as D

OUT = D.REPO / "tailor_data" / "voices"
BLOB = OUT / "fb400.blob"
INDEX = OUT / "fb400_index.parquet"
T, NMEL = 400, 80
REC = T * NMEL * 2
_VAD = None


def jobs(sources: list[str] | None = None) -> pd.DataFrame:
    """rows_table('voice') -> manifest row of one representative uid per (source, sha1)."""
    rt = D.rows_table("voice")
    out = []
    for source, sub in rt.groupby("source", sort=False):
        if sources and source not in sources:
            continue
        root = D.FEAT / source
        items = pd.read_parquet(root / "items_voice.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        man = pd.read_parquet(root / "manifest.parquet").set_index("uid")
        uid = items.set_index("sha1").uid.reindex(sub.sha1.to_numpy())
        if uid.isna().any():
            raise KeyError(f"{source}: {uid.isna().sum()} voice rows without an item")
        m = man.loc[uid.to_numpy()].reset_index()
        m["sha1"] = sub.sha1.to_numpy()
        m["source"] = source
        out.append(m)
    return pd.concat(out, ignore_index=True)


def speech_fbank(wav: np.ndarray) -> tuple[np.ndarray, int]:
    """VAD speech -> raw kaldi fbank (no CMN) -> centre T frames (tiled if shorter), float16; and speech frames."""
    global _VAD
    import torch
    import torchaudio.compliance.kaldi as kaldi

    from flag.features.voice import SR, Vad

    if _VAD is None:
        torch.set_num_threads(1)
        _VAD = Vad()
    speech, _ = _VAD(wav)
    x = torch.from_numpy(np.ascontiguousarray(speech, np.float32)).unsqueeze(0) * (1 << 15)
    mat = kaldi.fbank(x, num_mel_bins=NMEL, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=SR,
                      window_type="hamming", use_energy=False).numpy()
    n = len(mat)
    if n >= T:
        s = (n - T) // 2
        mat = mat[s : s + T]
    else:
        mat = np.tile(mat, (T // n + 1, 1))[:T]
    return mat.astype(np.float16), n


def cmn(x):
    """WeSpeaker per-segment mean normalisation over time; x (..., frames, 80), numpy or torch."""
    return x - x.mean(-2, keepdims=True) if isinstance(x, np.ndarray) else x - x.mean(-2, keepdim=True)


def _load(row: dict):
    from tailor.extract import load_item

    out = load_item((row, "vattr"))  # decoded 16 kHz mono, no VAD
    if out.get("error") or "wav" not in out:
        return row["source"], row["sha1"], None, 0, out.get("error", "no audio")
    try:
        fb, n = speech_fbank(out["wav"])
    except Exception as e:  # noqa: BLE001
        return row["source"], row["sha1"], None, 0, f"{type(e).__name__}: {e}"
    return row["source"], row["sha1"], fb.tobytes(), n, ""


def read_index() -> pd.DataFrame:
    if INDEX.exists():
        return pd.read_parquet(INDEX)
    return pd.DataFrame({"source": pd.Series([], dtype=str), "sha1": pd.Series([], dtype=str),
                         "slot": pd.Series([], dtype=np.int64), "frames": pd.Series([], dtype=np.int64)})


class Voices:
    """Read side: fbank records by (source, sha1)."""

    def __init__(self):
        idx = read_index()
        self.slot = pd.Series(idx.slot.to_numpy(), index=pd.MultiIndex.from_arrays([idx.source, idx.sha1]))
        self.mm = np.memmap(BLOB, np.float16, "r", shape=(len(idx), T, NMEL)) if len(idx) else None

    def slots(self, source: np.ndarray, sha1: np.ndarray) -> np.ndarray:
        """Slot per (source, sha1), -1 if missing."""
        key = pd.MultiIndex.from_arrays([np.asarray(source), np.asarray(sha1)])
        return self.slot.reindex(key).fillna(-1).to_numpy(np.int64)

    def get(self, slots: np.ndarray) -> np.ndarray:
        """(n, T, 80) float16, read in sorted order (sequential-ish disk access)."""
        o = np.argsort(slots)
        out = np.empty((len(slots), T, NMEL), np.float16)
        out[o] = self.mm[slots[o]]
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6, help="each decode worker grows to about 1.3 GB RSS; 12 workers "
                    "filled 15.8 GB RAM + swap and froze WSL on 2026-10-08")
    ap.add_argument("--sources", nargs="*", help="restrict to these sources; default all")
    a = ap.parse_args()
    from tailor.extract import _init_worker

    OUT.mkdir(parents=True, exist_ok=True)
    idx = read_index()
    n_rec = len(idx)
    size = BLOB.stat().st_size if BLOB.exists() else 0
    if size != n_rec * REC:  # crash between blob write and index save: drop the unindexed tail
        if size < n_rec * REC:
            raise RuntimeError(f"{BLOB}: {size} bytes < {n_rec} indexed records")
        with open(BLOB, "r+b") as fh:
            fh.truncate(n_rec * REC)
    J = jobs(a.sources)
    done = set(zip(idx.source, idx.sha1, strict=True))
    J = J[[(s, h) not in done for s, h in zip(J.source, J.sha1, strict=True)]]
    print(f"{len(J)} to dump ({n_rec} done)", flush=True)
    if not len(J):
        return
    new, errors, t0 = [], [], time.time()
    with open(BLOB, "ab") as fh, mp.get_context("spawn").Pool(a.workers, initializer=_init_worker,
                                                            maxtasksperchild=250) as pool:  # recycle: bounded RSS
        for i, (src, sha, b, n, err) in enumerate(pool.imap_unordered(_load, J.to_dict("records"), chunksize=8), 1):
            if b is None:
                errors.append((src, sha, err))
            else:
                fh.write(b)
                new.append((src, sha, n_rec + len(new), n))
            if i % 20000 == 0 or i == len(J):
                fh.flush()
                idx = pd.concat([idx, pd.DataFrame(new, columns=["source", "sha1", "slot", "frames"])], ignore_index=True)
                n_rec, new = len(idx), []
                idx.to_parquet(INDEX, index=False)
                el = time.time() - t0
                print(f"{i}/{len(J)} {i / el:.0f}/s errors {len(errors)}", flush=True)
    if errors:
        pd.DataFrame(errors, columns=["source", "sha1", "error"]).to_parquet(OUT / "fb400_errors.parquet", index=False)


if __name__ == "__main__":
    main()
