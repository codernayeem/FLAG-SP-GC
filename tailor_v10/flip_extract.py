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
import json
import sys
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

from tv2.flip import CHECK, OUT, PASSES, cos, load_images, model, prep  # noqa: E402,F401  (moved 2026-11-03)


def targets() -> pd.DataFrame:
    with snapshot(member_snapshot(P027)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr = D.rows_table("face")
    m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
    cv = fr.iloc[np.unique(trials.face[m])][["source", "sha1"]]
    dev = pd.DataFrame({"source": "challenge", "sha1": D.dev_pairs().face_sha1.unique()})
    return pd.concat([cv, dev]).drop_duplicates().reset_index(drop=True)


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
