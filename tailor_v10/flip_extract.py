"""tailor_v10 step 3 (2026-10-31): embeddings of HORIZONTALLY FLIPPED faces for the face encoders of p027, with the
exact cache recipes (tailor_v0 passes face/fgen/fgen2/fgen3/fgen4, each on the mirrored loose 224 image).

Faces: every dev face (4 lists) + every face of the CV trial cells used by cv_overall and mav_heard (flag and MAV
domains). A flipped image is a fixed per-input transform: no statistic of the test set is used and every pair is
still scored on its own (flip averaging = test-time augmentation, not adaptation).
arcface_r100 is not re-run: its cache already averages the original and the mirrored aligned crop (tailor.encoders).

Check before writing: on the first 64 faces the UNFLIPPED images must reproduce the cached embeddings (cosine >= 0.999).
Output: tailor_data/work/flip/<source>/<encoder>/{index.parquet (sha1, emb_row), emb.npy (float16), meta.json}

TV_ROOT=tailor_v7/x8 python tailor_v10/flip_extract.py
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from errors import P027  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_data" / "work" / "flip"
PASSES = {"facenet": ["facenet"], "fgen": ["clip_vitl14", "vggface_fc7"], "fgen2": ["clip_vith14", "farl_b16"],
          "fgen3": ["pe_core_l14", "metaclip2_vith14"], "fgen4": ["pe_core_g14"],
          "fgen5": ["metaclip2_g14"]}  # fgen5 added 2026-11-03 (step 8)
CHECK = 64


def targets() -> pd.DataFrame:
    with snapshot(member_snapshot(P027)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr = D.rows_table("face")
    m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
    cv = fr.iloc[np.unique(trials.face[m])][["source", "sha1"]]
    dev = pd.DataFrame({"source": "challenge", "sha1": D.dev_pairs().face_sha1.unique()})
    return pd.concat([cv, dev]).drop_duplicates().reset_index(drop=True)


def load_images(t: pd.DataFrame) -> dict[str, np.ndarray]:
    """Encoder inputs in target order (tailor.media.face_prep): r224 (N, 224, 224, 3) and fn (N, 160, 160, 3) uint8
    RGB; file content sha1 checked. A few MAV v2 images are not 224 px; the flip is applied after the resize (the
    resize filters are symmetric, so it commutes with a horizontal flip)."""
    from tailor.media import face_prep, load_image_bytes

    imgs = {"r224": np.zeros((len(t), 224, 224, 3), np.uint8), "fn": np.zeros((len(t), 160, 160, 3), np.uint8)}
    zips: dict[str, zipfile.ZipFile] = {}
    for src, sub in t.groupby("source"):
        items = pd.read_parquet(D.FEAT / src / "items_face.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        man = pd.read_parquet(D.FEAT / src / "manifest.parquet").set_index("uid")
        uid = items.set_index("sha1").uid.reindex(sub.sha1).to_numpy()
        assert not pd.isna(uid).any(), f"{src}: sha1 without item"
        for i, u, sha in zip(sub.index, uid, sub.sha1):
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
    return [{"r224": np.ascontiguousarray(a), "fn": np.ascontiguousarray(b)} for a, b in zip(r, f)]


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
                    out.append(net(torch.from_numpy(fn[i : i + 64].transpose(0, 3, 1, 2).copy()).to(DEVICE)).float().cpu().numpy())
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
    from tailor.general5 import FaceGeneral5GPU

    return FaceGeneral5GPU()


def cos(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def main() -> None:
    import torch

    t = targets()
    print(f"targets: {len(t)} faces {t.source.value_counts().to_dict()}", flush=True)
    imgs = load_images(t)
    chunk = 512
    for which, encs in PASSES.items():
        if all((OUT / s / e / "emb.npy").exists() for e in encs for s in t.source.unique()):
            print(f"[{which}] done already", flush=True)
            continue
        m = model(which)
        # parity: unflipped images vs the cache
        got = m(prep(imgs, slice(0, CHECK), False))
        for e in encs:
            ref = np.concatenate([D.gather(s, e, g.sha1.to_numpy()) for s, g in t.iloc[:CHECK].groupby("source", sort=False)])
            c = cos(got[e], ref)
            print(f"[{which}] parity {e}: min cos {c.min():.4f}, mean {c.mean():.5f}", flush=True)
            assert c.min() >= 0.999, f"{e}: recipe does not reproduce the cache"
        res = {e: [] for e in encs}
        for a in range(0, len(t), chunk):
            out = m(prep(imgs, slice(a, a + chunk), True))
            for e in encs:
                res[e].append(np.asarray(out[e], np.float16))
            print(f"[{which}] {a + chunk} / {len(t)}", flush=True)
        for e in encs:
            x = np.concatenate(res[e])
            for s, g in t.groupby("source"):
                d = OUT / s / e
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / "emb.npy", x[g.index.to_numpy()])
                pd.DataFrame({"sha1": g.sha1.to_numpy(), "emb_row": np.arange(len(g))}).to_parquet(d / "index.parquet")
                (d / "meta.json").write_text(json.dumps({
                    "encoder": e, "transform": "horizontal flip of the loose 224 image, then the cache recipe",
                    "parity_unflipped_min_cos": float(cos(got[e], np.concatenate([D.gather(s2, e, g2.sha1.to_numpy()) for s2, g2 in t.iloc[:CHECK].groupby("source", sort=False)])).min()),
                    "date": datetime.now(timezone.utc).isoformat(), "faces": len(g)}, indent=1))
        del m
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
