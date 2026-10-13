"""Leakage audit (report only, never feeds training or scoring).

For every unique dev face and voice, the highest cosine to any face / voice of the external training sources
(arcface_r100 for faces, wespeaker_r293 for voices). A high fraction of near-duplicates would mean dev
identities also sit in the external training data, so dev gains would not carry over to eval.
Nothing is mapped to names or real-world identities.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import th

SOURCES = ["mavv1", "mavv2", "mavv3", "vox2test", "voxblink2"] + th.VOX2DEV


def max_cos(q: np.ndarray, pack: th.Pack, enc: str, dev_t) -> tuple[np.ndarray, dict]:
    qt = torch.tensor(q, device=dev_t, dtype=torch.float16)
    best = torch.full((len(q),), -1.0, device=dev_t)
    per = {}
    for s in SOURCES:
        b = pack.block(s, enc)
        if b is None:
            continue
        x = torch.tensor(b[1], device=dev_t, dtype=torch.float16)
        m = torch.full((len(q),), -1.0, device=dev_t)
        for i in range(0, len(x), 65536):
            m = torch.maximum(m, (qt @ x[i:i + 65536].t()).max(1).values.float())
        per[s] = m.cpu().numpy()
        best = torch.maximum(best, m)
        del x
    return best.cpu().numpy(), per


def run(pack: th.Pack, out, dev_t):
    d = pack.pairs("dev")
    res = {}
    for mod, enc, col in [("face", "arcface_r100", "face_sha1"), ("voice", "wespeaker_r293", "voice_sha1")]:
        sha = pd.unique(d[col])
        q = pack.gather("challenge", enc, sha)
        q = q[~np.isnan(q[:, 0])]
        best, per = max_cos(q, pack, enc, dev_t)
        # reference: same statistic for FLAG train faces/voices (70 ids, disjoint from dev by construction)
        tr = pack.pairs("challenge")
        qt = pack.gather("challenge", enc, pd.unique(tr[col]))
        best_tr, _ = max_cos(qt[~np.isnan(qt[:, 0])], pack, enc, dev_t)
        res[mod] = {"n": int(len(q)),
                    "dev_quantiles": np.percentile(best, [50, 90, 99]).round(3).tolist(),
                    "train_quantiles": np.percentile(best_tr, [50, 90, 99]).round(3).tolist(),
                    "dev_frac_gt": {t: round(float((best > t).mean()), 4) for t in (0.5, 0.6, 0.7, 0.9)},
                    "train_frac_gt": {t: round(float((best_tr > t).mean()), 4) for t in (0.5, 0.6, 0.7, 0.9)},
                    "dev_frac_gt06_by_source": {s: round(float((v > 0.6).mean()), 4) for s, v in per.items()}}
        print(mod, json.dumps(res[mod]), flush=True)
    json.dump(res, open(out / "audit.json", "w"), indent=1)
    return res
