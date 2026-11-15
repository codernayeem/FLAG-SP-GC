"""P0.5 INSTRUMENT: scoring-time block ablation. For each fold run (k1-k4, 3 seeds) of a family, eval similarity =
cosine of the tower outputs (no score cues) with one encoder block zeroed after the Center (the towers were trained
with input dropout, so a missing block is in-distribution-ish). Reads the 4 cells per ablation vs the full input.

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v15:tailor_v15/instruments:tailor_v13:tailor_v13/compliant:tailor_v1:tailor_v2:tailor_v0:src \
CUDA_VISIBLE_DEVICES= nice .venv/bin/python tailor_v15/instruments/ablate.py M: S:   -> tailor_v15/ablate.csv
"""
import glob
import sys

import numpy as np
import pandas as pd
import torch
import yaml

import read as R
from tv1 import data as D
from tv1.model import Center
from tv1.train import project
from tv2.system import load_model

DROP = {"face": None, "voice": None}
_fwd = Center.forward


def fwd(self, x):
    y = _fwd(self, x)
    for m in ("face", "voice"):
        j = DROP[m]
        if j is not None and getattr(self, "_mod", None) == m:
            a, b = self.blocks[j]
            y = y.clone()
            y[:, a:b] = 0
    return y


Center.forward = fwd


def fam_ablate(member: str) -> pd.DataFrame:
    e = R.ev()
    member = R.full_name(member)
    out = {}
    for k in (1, 2, 3, 4):
        d = R.F.run_dir(f"{member}_k{k}")
        cfg = yaml.safe_load(open(d / "config.yaml"))
        fe, ve = list(cfg["face"]), list(cfg["voice"])
        efu, evu = e.face_sha1.unique(), e.voice_sha1.unique()
        fx = D.features("lists_eval", fe, efu).astype(np.float32)
        vx = D.features("lists_eval", ve, evu).astype(np.float32)
        fi = pd.Index(efu).get_indexer(e.face_sha1)
        vi = pd.Index(evu).get_indexer(e.voice_sha1)
        variants = [("full", None, None)] + [(f"-{n}", "face", j) for j, n in enumerate(fe)] + \
                   [(f"-{n}", "voice", j) for j, n in enumerate(ve)]
        for ck in sorted(glob.glob(f"{d}/models/seed*.pt")):
            model = load_model(torch.load(ck, map_location="cpu", weights_only=False))
            model.face.net[0]._mod, model.voice.net[0]._mod = "face", "voice"
            with torch.no_grad():
                for name, m, j in variants:
                    DROP["face"] = DROP["voice"] = None
                    if m:
                        DROP[m] = j
                    zf, zv = project(model.face, fx), project(model.voice, vx)
                    s = (zf[fi] * zv[vi]).sum(1)
                    out.setdefault(name, []).append(s)
    DROP["face"] = DROP["voice"] = None
    full = np.mean(out["full"], 0)
    rows = []
    for name, ss in out.items():
        s = np.mean(ss, 0)
        rows.append({"fam": member, "ablate": name, **R.reading(s, None if name == "full" else full)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.concat([fam_ablate(m) for m in sys.argv[1:]])
    pd.set_option("display.width", 250)
    print(df.drop(columns=["jk_lo", "jk_hi"], errors="ignore").to_string(index=False))
    df.to_csv(R.HERE / "ablate.csv", index=False)
