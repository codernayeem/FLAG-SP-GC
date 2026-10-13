"""Export tailor caches in nym_data's parquet layout (tailor_data/nym_layout/, gitignored).

    python -m tailor.export_nym [--sources challenge nym_aug_faces ...]

Layout (mirrors nym_data/face/<model>/ and nym_data/voice/<model>/):
  <modality>/<encoder>/train_real_<encoder>.parquet          index = train pair_id (6,485 rows)
  <modality>/<encoder>/dev_<track>_<lang>_<encoder>.parquet  index = dev pair_id, list order
  <modality>/<encoder>/train_aug_<kind>_<encoder>.parquet    index = train pair_id (nym aug files)
  voice/<encoder>/train_shift_<encoder>.parquet              index = train pair_id (SKT shift set)
  external/<source>/<encoder>.parquet + metadata.parquet     row-aligned, one row per item
Windowed voice encoders also get `<name>_seg_mean` / `<name>_seg_std` files: mean and standard
deviation of the L2-normalised segment embeddings (std is 0 for single-segment clips).
Columns are f0..f{d-1} (float32); `face_attr` / `face_quality` keep their named columns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from flag.features import cache
from tailor import paths, sources

FACE = {"senet50_vggface2", "facenet", "arcface_r50", "arcface_r100", "adaface_ir101", "adaface_ir50",
        "mivolo_v2", "insightface_genderage"}
NAMED: dict[str, list[str]] = {
    "mivolo_v2": ["age", "p_male"],
    "insightface_genderage": ["p_male", "age"],
    "audeering_age_gender": ["age", "p_female", "p_male", "p_child"],
    "moorlee_gender": ["p_male"],
}


def out_root() -> Path:
    return paths.data_root() / "nym_layout"


def encoders(source: str) -> list[str]:
    root = paths.features(source)
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "emb.npy").exists()) if root.exists() else []


def _frame(emb: np.ndarray, index, enc: str) -> pd.DataFrame:
    cols = NAMED.get(enc, [f"f{i}" for i in range(emb.shape[1])])
    return pd.DataFrame(emb.astype(np.float32), index=pd.Index(index, name="pair_id"), columns=cols)


def seg_stats(source: str, enc: str) -> tuple[pd.Index, np.ndarray, np.ndarray] | None:
    d = paths.features(source) / enc
    if not (d / "windows.npy").exists():
        return None
    w = np.load(d / "windows.npy").astype(np.float32)
    owner = pd.read_parquet(d / "windows.parquet").sha1.to_numpy()
    codes, uniq = pd.factorize(owner)
    n = np.bincount(codes).astype(np.float32)[:, None]
    mean = np.zeros((len(uniq), w.shape[1]), np.float32)
    np.add.at(mean, codes, w)
    mean /= n
    sq = np.zeros_like(mean)
    np.add.at(sq, codes, (w - mean[codes]) ** 2)
    return pd.Index(uniq), mean, np.sqrt(sq / n)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def export_pairs(source: str, rows: dict[str, pd.DataFrame], prefix_of) -> int:
    """rows: split name -> DataFrame(pair_id, face_sha1, voice_sha1) in list order."""
    n = 0
    for enc in encoders(source):
        mod = "face" if enc in FACE else "voice"
        idx, emb, _ = cache.read(enc, paths.features(source))
        pos = pd.Series(np.arange(len(idx)), index=idx.sha1)
        stats = seg_stats(source, enc) if mod == "voice" else None
        for split, df in rows.items():
            sha = df[f"{mod}_sha1"]
            ok = sha.isin(pos.index).to_numpy()
            if not ok.any():
                continue
            name = prefix_of(split, enc)
            base = out_root() / mod / enc
            _write(_frame(emb[pos[sha[ok]].to_numpy()], df.pair_id[ok], enc), base / f"{name}.parquet")
            if stats is not None:
                sidx, mean, std = stats
                spos = pd.Series(np.arange(len(sidx)), index=sidx)
                have = sha.isin(spos.index).to_numpy()
                r = spos[sha[have]].to_numpy()
                _write(_frame(mean[r], df.pair_id[have], enc), base / f"{name}_seg_mean.parquet")
                _write(_frame(std[r], df.pair_id[have], enc), base / f"{name}_seg_std.parquet")
            n += 1
    return n


def export_challenge() -> int:
    idx = sources.challenge_index()
    rows = {"train_real": idx[idx.split == "train"].sort_values("row_in_list")}
    for (track, lang), g in idx[idx.split == "dev"].groupby(["track", "lang"]):
        rows[f"dev_{track}_{lang}"] = g.sort_values("row_in_list")
    return export_pairs("challenge", rows, lambda split, enc: f"{split}_{enc}")


def export_train_by_file(source: str, key: str) -> int:
    """nym aug / shift: map each item back to the train pairs whose file it came from."""
    idx = sources.challenge_index()
    tr = idx[idx.split == "train"].sort_values("row_in_list")
    items_path = paths.features(source) / f"items_{'face' if key == 'face' else 'voice'}.parquet"
    items = pd.read_parquet(items_path)
    rows = {}
    if source == "train_shift":
        rows["train_shift"] = tr
        return export_pairs(source, rows, lambda split, enc: f"{split}_{enc}")
    # nym aug files: <aug>/English/<id>/<name>; the original is <modality>s/English/<id>/<name>
    tail = tr[f"{key}_path"].str.extract(r"(English/[^/]+/[^/]+)$")[0]
    for aug, g in items.groupby("aug"):
        m = g.assign(t=g.uid.str.extract(r"(English/[^/]+/[^/]+)$")[0])[["t", "sha1"]]
        joined = tr.assign(t=tail.to_numpy()).merge(m, on="t", how="inner", suffixes=("", "_aug"))
        df = joined[["pair_id", "sha1"]].rename(columns={"sha1": f"{key}_sha1"})
        rows[aug] = df
    return export_pairs(source, rows, lambda split, enc: f"train_aug_{split}_{enc}")


def export_external(source: str) -> int:
    n = 0
    for enc in encoders(source):
        idx, emb, _ = cache.read(enc, paths.features(source))
        base = out_root() / "external" / source
        _write(idx.drop(columns=["emb_row"]).reset_index(drop=True), base / f"metadata_{enc}.parquet")
        pd.DataFrame(emb.astype(np.float32), columns=NAMED.get(enc, [f"f{i}" for i in range(emb.shape[1])])).to_parquet(base / f"{enc}.parquet")
        n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=sources.ALL_SOURCES)
    a = ap.parse_args(argv)
    for s in a.sources:
        if not (paths.features(s) / "extract_report.json").exists():
            print(f"{s}: not extracted yet, skipped")
            continue
        if s == "challenge":
            n = export_challenge()
        elif s == "nym_aug_faces":
            n = export_train_by_file(s, "face")
        elif s in ("nym_aug_voices", "train_shift"):
            n = export_train_by_file(s, "voice")
        else:
            n = export_external(s)
        print(f"{s}: {n} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
