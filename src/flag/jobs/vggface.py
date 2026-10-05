"""Kaggle job: torch VGG-Face features (fc7 + pool5) with a parity check against the provided fc7.

    python -m flag.jobs.vggface [--index <external index.parquet>] [--parity 300]

Writes $FLAG_OUT/features/vggface_fc7t (4096-d fc7, torch port) and vggface_pool5 (25088-d, for
fine-tuning fc6/fc7), plus reports/vggface.json with the parity numbers. With --index, only the
faces of that index are processed (e.g. external identities); the caches then hold those faces.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flag.config import get_paths
from flag.data.index import build_index
from flag.features import cache
from flag.features.vggface import WEIGHTS_URL, extract, load_image, load_vggface
from flag.ledger import git_sha

BATCH = 64


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="")
    ap.add_argument("--parity", type=int, default=300)
    ap.add_argument("--no-pool5", action="store_true")
    a = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    feat_root = out / "features"
    report: dict = {"timings_s": {}}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    weights = (
        Path("/kaggle/tmp/vgg_face_weights.h5")
        if Path("/kaggle").exists()
        else Path("vgg_face_weights.h5")
    )
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.exists():
        urllib.request.urlretrieve(WEIGHTS_URL, weights)
    trunk, top = load_vggface(str(weights))
    trunk, top = trunk.to(device), top.to(device)

    paths = get_paths()
    index = pd.read_parquet(a.index) if a.index else build_index(paths)
    uniq = index.drop_duplicates("face_sha1")[["face_sha1", "face_path"]].reset_index(drop=True)
    report["unique_faces"] = len(uniq)

    t = time.time()
    p5_parts, fc7_parts = [], []
    for i in range(0, len(uniq), BATCH):
        batch = np.stack(
            [load_image(paths.data_root / p) for p in uniq.face_path.iloc[i : i + BATCH]]
        )
        p5, fc7 = extract(trunk, top, batch, device)
        fc7_parts.append(fc7)
        if not a.no_pool5:
            p5_parts.append(p5)
    fc7 = np.concatenate(fc7_parts)
    report["timings_s"]["extract"] = time.time() - t
    idx = pd.DataFrame({"sha1": uniq.face_sha1, "path": uniq.face_path})
    meta = {
        "checkpoint": WEIGHTS_URL,
        "preprocessing": "organiser load_img: resize 224, RGB->BGR, minus VGG-Face means",
        "git_sha": git_sha(),
    }
    cache.write("vggface_fc7t", idx, fc7, {**meta, "layer": "fc7 (ReLU)"}, feat_root)
    if p5_parts:
        cache.write(
            "vggface_pool5",
            idx,
            np.concatenate(p5_parts).astype(np.float32),
            {**meta, "layer": "pool5 (512x7x7, flattened C,H,W)"},
            feat_root,
        )

    # Parity with the organiser-provided fc7 (attach flag27-feat-vggface-fc7)
    if a.parity and not a.index:
        found = None
        for meta_path in Path("/kaggle/input").rglob("meta.json"):
            m = json.loads(meta_path.read_text())
            if m.get("encoder") == "vggface_fc7":
                found = meta_path.parent
        if found is not None:
            ref_index = pd.read_parquet(found / "index.parquet")
            ref_emb = np.load(found / "emb.npy").astype(np.float32)
            pos = pd.Series(ref_index.emb_row.to_numpy(), index=ref_index.sha1)
            n = min(a.parity, len(uniq))
            sel = uniq.face_sha1.iloc[:n]
            ref = ref_emb[pos.loc[sel].to_numpy()]
            mine = fc7[:n]
            cos = (ref * mine).sum(1) / (
                np.linalg.norm(ref, axis=1) * np.linalg.norm(mine, axis=1) + 1e-12
            )
            report["parity"] = {
                "n": int(n),
                "cosine_min": float(cos.min()),
                "cosine_mean": float(cos.mean()),
                "max_abs_diff": float(np.abs(ref - mine).max()),
                "ref_norm_mean": float(np.linalg.norm(ref, axis=1).mean()),
                "mine_norm_mean": float(np.linalg.norm(mine, axis=1).mean()),
            }
        else:
            report["parity"] = "provided vggface_fc7 dataset not attached"
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "vggface.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    ok = isinstance(report.get("parity"), dict) and report["parity"]["cosine_min"] > 0.99
    return 0 if (a.index or ok or not a.parity) else 1


if __name__ == "__main__":
    sys.exit(main())
