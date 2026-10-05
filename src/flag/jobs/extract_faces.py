"""Kaggle job: detect/align every unique face once, then run the face encoders.

    python -m flag.jobs.extract_faces --encoders arcface_r50,arcface_r100,adaface_ir101

Writes $FLAG_OUT/features/{face_aligned,face_quality,face_attr,<encoders>}/ and
$FLAG_OUT/reports/faces.json (fallback rate per list, timings).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from flag.config import get_paths
from flag.data.index import build_index
from flag.features import cache
from flag.features.face import (
    ADAFACE_REPO,
    ADAFACE_REVISION,
    INSIGHTFACE_RELEASE,
    AdaFaceRecognizer,
    Aligner,
    GenderAge,
    InsightFaceRecognizer,
    quality,
)
from flag.ledger import git_sha

BATCH = 128
FALLBACK_ALERT = 0.05
PREPROC = "SCRFD det_10g on 2x upscale of 56px-padded image; norm_crop 112 (5-point); flip TTA"


def recognizer(name: str):
    if name == "arcface_r50":
        r = InsightFaceRecognizer("buffalo_l", "w600k_r50")
        return r, {
            "checkpoint": f"insightface buffalo_l/{r.path.name}",
            "source": INSIGHTFACE_RELEASE.format("buffalo_l"),
            "training_data": "WebFace600K (insightface model zoo)",
        }
    if name == "arcface_r100":
        r = InsightFaceRecognizer("antelopev2", "glintr100")
        return r, {
            "checkpoint": f"insightface antelopev2/{r.path.name}",
            "source": INSIGHTFACE_RELEASE.format("antelopev2"),
            "training_data": "Glint360K (insightface model zoo)",
        }
    if name == "adaface_ir101":
        return AdaFaceRecognizer(), {
            "checkpoint": f"hf:{ADAFACE_REPO}@{ADAFACE_REVISION}",
            "source": f"https://huggingface.co/{ADAFACE_REPO}",
            "training_data": "WebFace12M",
        }
    raise ValueError(name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="arcface_r50,arcface_r100,adaface_ir101")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N unique faces")
    ap.add_argument(
        "--index", default="", help="index parquet (e.g. external data); default: v4 lists"
    )
    args = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    feat_root = out / "features"
    report: dict = {"timings_s": {}, "errors": {}}

    t = time.time()
    paths = get_paths()
    index = pd.read_parquet(args.index) if args.index else build_index(paths)
    (out / "data").mkdir(parents=True, exist_ok=True)
    index.to_parquet(out / "data" / "index.parquet", index=False)
    uniq = index.drop_duplicates("face_sha1")[["face_sha1", "face_path"]].reset_index(drop=True)
    if args.limit:
        uniq = uniq.iloc[: args.limit]
    report["timings_s"]["index"] = time.time() - t
    report["unique_faces"] = len(uniq)
    base_meta = {"git_sha": git_sha(), "preprocessing": PREPROC}

    # Pass 1: detection, alignment, quality, gender/age
    t = time.time()
    aligner, ga = Aligner(), GenderAge()
    crops = np.zeros((len(uniq), 112, 112, 3), np.uint8)
    qual, attr = [], []
    for i, p in enumerate(uniq.face_path):
        img = cv2.imread(str(paths.data_root / p))
        if img is None:
            raise FileNotFoundError(p)
        det = aligner(img)
        crops[i] = det.aligned
        qual.append(quality(det))
        attr.append(ga(img, det.bbox))
    report["timings_s"]["detect_align_attr"] = time.time() - t

    idx = pd.DataFrame({"sha1": uniq.face_sha1, "path": uniq.face_path})
    q = pd.DataFrame(qual)
    qcols = ["det_score", "box_size", "blur_lapvar", "yaw_proxy"]
    cache.write(
        "face_quality",
        pd.concat([idx, q], axis=1),
        np.nan_to_num(q[qcols].to_numpy(np.float32)),
        {**base_meta, "columns": qcols, "detector": "buffalo_l det_10g"},
        feat_root,
    )
    cache.write(
        "face_attr",
        idx,
        np.array(attr, np.float32),
        {
            **base_meta,
            "columns": ["p_male", "age"],
            "checkpoint": "insightface buffalo_l/genderage.onnx",
        },
        feat_root,
    )
    d = feat_root / "face_aligned"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "crops.npy", crops)
    pd.concat([idx, q[["aligned"]]], axis=1).to_parquet(d / "index.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({**base_meta, "format": "uint8 BGR 112x112"}))

    # Fallback rate per list (pairs whose face was not detected)
    ok = dict(zip(uniq.face_sha1, q.aligned, strict=True))
    lists = index.split + "/" + index.track + "/" + index.lang
    fb = (~index.face_sha1.map(ok).fillna(True).astype(bool)).groupby(lists).mean()
    report["fallback_rate"] = fb.round(4).to_dict()
    report["fallback_alert"] = [k for k, v in fb.items() if v > FALLBACK_ALERT]

    # Pass 2: recognition encoders on aligned crops
    for name in [e for e in args.encoders.split(",") if e]:
        t = time.time()
        try:
            rec, meta = recognizer(name)
            emb = np.concatenate([rec(crops[i : i + BATCH]) for i in range(0, len(crops), BATCH)])
            cache.write(name, idx, emb, {**base_meta, **meta}, feat_root)
        except Exception as e:  # noqa: BLE001 - one broken encoder must not lose the others
            report["errors"][name] = f"{type(e).__name__}: {e}"
        report["timings_s"][name] = time.time() - t

    try:
        import torch

        report["max_torch_vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
    except Exception:  # noqa: BLE001
        pass
    (out / "reports").mkdir(exist_ok=True)
    (out / "reports" / "faces.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
