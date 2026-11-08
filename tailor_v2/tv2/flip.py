"""Face flip averaging (test-time augmentation) for frozen systems (tailor_v11 step 0, 2026-11-03; logic from
tailor_v10/flip_extract.py and flip_score.py, which now import it).

Each face encoder block of a member becomes L2(L2(e(x)) + L2(e(flip x))), then the usual 1/sqrt(k) block scaling of
tv1.data.features; attribute blocks are unchanged. arcface_r100 already averages the original and the mirrored aligned
crop in its cache (tailor.encoders), so its block is the cached one. A mirrored image is a fixed per-input transform:
no statistic of the test set is used and every pair is still scored on its own (not Tier A or B).

Flipped embeddings: tailor_data/work/flip/<source>/<encoder>/{index.parquet (sha1, emb_row), emb.npy (float16),
meta.json}, made with the exact tailor_v0 cache recipe on the mirrored loose 224 image (passes face(facenet), fgen,
fgen2, fgen3, fgen4, fgen5, fgen7). Before writing, the UNFLIPPED images must reproduce the cache (cosine >= 0.999).

python -m tv2.flip extract SOURCE [--encoders a,b] [--system NAME]   # every face of SOURCE (GPU, appends missing)
python -m tv2.flip check SOURCE --system NAME                         # are all flipped embeddings present?
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tv1 import data as D

OUT = D.REPO / "tailor_data" / "work" / "flip"
PASSES = {"facenet": ["facenet"], "fgen": ["clip_vitl14", "vggface_fc7"], "fgen2": ["clip_vith14", "farl_b16"],
          "fgen3": ["pe_core_l14", "metaclip2_vith14"], "fgen4": ["pe_core_g14"], "fgen5": ["metaclip2_g14"],
          "fgen7": ["clip_bigg14"]}  # fgen7: tailor_v11 step B
SELF_FLIPPED = {"arcface_r100"}
CHECK = 64


# ---------------------------------------------------------------- scoring side


def flip_index(source: str, enc: str) -> pd.Series:
    idx = pd.read_parquet(OUT / source / enc / "index.parquet")
    return pd.Series(idx.emb_row.to_numpy(), index=idx.sha1.to_numpy())


def flip_gather(source: str, enc: str, sha1: np.ndarray) -> np.ndarray:
    rows = flip_index(source, enc).reindex(sha1).to_numpy()
    assert not np.isnan(rows.astype(float)).any(), f"{source}/{enc}: flipped embedding missing"
    x = np.load(OUT / source / enc / "emb.npy")[rows.astype(np.int64)].astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def tta_features(source: str, encoders: list[str], sha1: np.ndarray) -> np.ndarray:
    """tv1.data.features with flip-averaged face embedding blocks."""
    emb = [e for e in encoders if e not in D.ATTR]
    parts = []
    for e in emb:
        a = D.gather(source, e, sha1)
        if e not in SELF_FLIPPED:
            a = a + flip_gather(source, e, sha1)
            a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
        parts.append(a / np.sqrt(len(emb)))
    parts += [D.gather_attr(source, e, sha1) for e in encoders if e in D.ATTR]
    return np.concatenate(parts, axis=1)


def system_encoders(name: str) -> list[str]:
    from tv2.system import SYSTEMS

    meta = json.loads((SYSTEMS / name / "system.json").read_text())
    encs = {e for m in meta["members"].values() for e in m["face"] if e not in D.ATTR and e not in SELF_FLIPPED}
    return sorted(encs)


def missing(source: str, encoders: list[str], sha1: np.ndarray) -> dict[str, int]:
    out = {}
    for e in encoders:
        have = flip_index(source, e).index if (OUT / source / e / "index.parquet").exists() else pd.Index([])
        n = int((~pd.Index(sha1).isin(have)).sum())
        if n:
            out[e] = n
    return out


# ---------------------------------------------------------------- extraction side (GPU)


def load_images(t: pd.DataFrame) -> dict[str, np.ndarray]:
    """Encoder inputs in target order (tailor.media.face_prep): r224 (N, 224, 224, 3) and fn (N, 160, 160, 3) uint8
    RGB; file content sha1 checked. A few MAV v2 images are not 224 px; the flip is applied after the resize (the
    resize filters are symmetric, so it commutes with a horizontal flip). t: source, sha1 (RangeIndex)."""
    from tailor.media import face_prep, load_image_bytes

    imgs = {"r224": np.zeros((len(t), 224, 224, 3), np.uint8), "fn": np.zeros((len(t), 160, 160, 3), np.uint8)}
    zips: dict[str, zipfile.ZipFile] = {}
    for src, sub in t.groupby("source"):
        items = pd.read_parquet(D.FEAT / src / "items_face.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        man = pd.read_parquet(D.FEAT / src / "manifest.parquet").set_index("uid")
        uid = items.set_index("sha1").uid.reindex(sub.sha1).to_numpy()
        assert not pd.isna(uid).any(), f"{src}: sha1 without item"
        for i, u, sha in zip(sub.index, uid, sub.sha1, strict=True):
            row = man.loc[u]
            if row.loader == "zip":
                z = zips.get(row.container) or zips.setdefault(row.container, zipfile.ZipFile(row.container))
                data = z.read(row.ref)
            else:
                data = Path(row.ref).read_bytes()
            assert hashlib.sha1(data).hexdigest() == sha, f"{src} {u}: content changed"
            f = face_prep(load_image_bytes(data))
            imgs["r224"][i], imgs["fn"][i] = f["r224"], f["fn"]
        print(f"  loaded {src}: {len(sub)}", flush=True)
    return imgs


def prep(imgs: dict, sl: slice, flip: bool) -> list[dict]:
    r, f = imgs["r224"][sl], imgs["fn"][sl]
    if flip:
        r, f = r[:, :, ::-1], f[:, :, ::-1]
    return [{"r224": np.ascontiguousarray(a), "fn": np.ascontiguousarray(b)} for a, b in zip(r, f, strict=True)]


def model(which: str):
    if which == "facenet":
        import torch
        from facenet_pytorch import InceptionResnetV1
        from tailor.encoders import DEVICE, l2n

        net = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)

        def run(faces):  # FaceGPU.facenet: loose image PIL resize 160 bilinear, (x/255 - 0.5)/0.5, fp32, L2
            fn = (np.stack([f["fn"] for f in faces]).astype(np.float32) / 255.0 - 0.5) / 0.5
            out = []
            with torch.no_grad():
                for i in range(0, len(fn), 64):
                    x = torch.from_numpy(fn[i : i + 64].transpose(0, 3, 1, 2).copy()).to(DEVICE)
                    out.append(net(x).float().cpu().numpy())
            return {"facenet": l2n(np.concatenate(out))}

        return run
    if which == "fgen":
        from tailor.general import FaceGeneralGPU

        return FaceGeneralGPU()
    if which == "fgen2":
        from tailor.general2 import FaceGeneral2GPU

        return FaceGeneral2GPU()
    if which == "fgen3":
        from tailor.general3 import FaceGeneral3GPU

        return FaceGeneral3GPU()
    if which == "fgen4":
        from tailor.general4 import FaceGeneral4GPU

        return FaceGeneral4GPU()
    if which == "fgen5":
        from tailor.general5 import FaceGeneral5GPU

        return FaceGeneral5GPU()
    if which == "fgen7":
        from tailor.general7 import FaceGeneral7GPU

        return FaceGeneral7GPU()
    raise ValueError(which)


def cos(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def write(source: str, enc: str, sha1: np.ndarray, x: np.ndarray, parity: float) -> None:
    """Append rows (sha1 not yet stored) to OUT/source/enc; existing rows are kept unchanged."""
    d = OUT / source / enc
    d.mkdir(parents=True, exist_ok=True)
    if (d / "index.parquet").exists():
        old = pd.read_parquet(d / "index.parquet")
        emb = np.load(d / "emb.npy")
        keep = ~pd.Index(sha1).isin(old.sha1)
        sha1, x = sha1[keep], x[keep]
        emb = np.concatenate([emb, x.astype(np.float16)])
        idx = pd.concat([old, pd.DataFrame({"sha1": sha1, "emb_row": len(old) + np.arange(len(sha1))})])
        meta = json.loads((d / "meta.json").read_text())
        meta.setdefault("appends", []).append({"date": datetime.now(timezone.utc).isoformat(), "faces": len(sha1),
                                               "parity_unflipped_min_cos": parity})
    else:
        emb = x.astype(np.float16)
        idx = pd.DataFrame({"sha1": sha1, "emb_row": np.arange(len(sha1))})
        meta = {"encoder": enc, "transform": "horizontal flip of the loose 224 image, then the cache recipe",
                "parity_unflipped_min_cos": parity, "date": datetime.now(timezone.utc).isoformat()}
    meta["faces"] = len(idx)
    assert idx.sha1.is_unique and len(idx) == len(emb)
    np.save(d / "emb.npy.tmp.npy", emb)
    idx.reset_index(drop=True).to_parquet(d / "index.parquet.tmp")
    (d / "emb.npy.tmp.npy").rename(d / "emb.npy")
    (d / "index.parquet.tmp").rename(d / "index.parquet")
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def extract(t: pd.DataFrame, encoders: list[str] | None = None, chunk: int = 512) -> None:
    """Flipped embeddings for the faces t (source, sha1), only for (source, encoder) rows not stored yet."""
    import torch

    t = t[["source", "sha1"]].drop_duplicates().reset_index(drop=True)
    want = set(encoders) if encoders else {e for es in PASSES.values() for e in es}
    for which, encs in PASSES.items():
        encs = [e for e in encs if e in want]
        if not encs:
            continue
        todo = np.zeros(len(t), bool)
        for s, g in t.groupby("source"):
            for e in encs:
                have = flip_index(s, e).index if (OUT / s / e / "index.parquet").exists() else pd.Index([])
                todo[g.index[~g.sha1.isin(have).to_numpy()]] = True
        if not todo.any():
            print(f"[{which}] done already", flush=True)
            continue
        sub = t[todo].reset_index(drop=True)
        print(f"[{which}] {len(sub)} faces {sub.source.value_counts().to_dict()}", flush=True)
        imgs = load_images(sub)
        m = model(which)
        n = min(CHECK, len(sub))
        got = m(prep(imgs, slice(0, n), False))
        par = {}
        for e in encs:
            ref = np.concatenate([D.gather(s, e, g.sha1.to_numpy()) for s, g in sub.iloc[:n].groupby("source", sort=False)])
            c = cos(got[e], ref)
            par[e] = float(c.min())
            print(f"[{which}] parity {e}: min cos {c.min():.4f}, mean {c.mean():.5f}", flush=True)
            assert c.min() >= 0.999, f"{e}: recipe does not reproduce the cache"
        res = {e: [] for e in encs}
        for a in range(0, len(sub), chunk):
            out = m(prep(imgs, slice(a, a + chunk), True))
            for e in encs:
                res[e].append(np.asarray(out[e], np.float16))
            print(f"[{which}] {min(a + chunk, len(sub))} / {len(sub)}", flush=True)
        for e in encs:
            x = np.concatenate(res[e])
            for s, g in sub.groupby("source"):
                write(s, e, g.sha1.to_numpy(), x[g.index.to_numpy()], par[e])
        del m, imgs
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", flush=True)


def source_faces(source: str) -> pd.DataFrame:
    sha = pd.read_parquet(D.FEAT / source / "items_face.parquet", columns=["sha1"]).sha1.unique()
    return pd.DataFrame({"source": source, "sha1": sha})


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("extract", "check"):
        p = sp.add_parser(c)
        p.add_argument("source")
        p.add_argument("--encoders")
        p.add_argument("--system")
    a = ap.parse_args()
    encs = a.encoders.split(",") if a.encoders else (system_encoders(a.system) if a.system else None)
    t = source_faces(a.source)
    if a.cmd == "extract":
        extract(t, encs)
    else:
        miss = missing(a.source, encs or sorted({e for es in PASSES.values() for e in es}), t.sha1.to_numpy())
        print(json.dumps({"source": a.source, "faces": len(t), "missing": miss}, indent=1))
        raise SystemExit(1 if miss else 0)


if __name__ == "__main__":
    main()
