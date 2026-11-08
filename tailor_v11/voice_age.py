"""tailor_v11 step C gate (2026-11-03): does a ridge voice-age model on more voice encoders predict the face age
better? Same recipe as tv1.attrs.fit_voice_age (identity-mean MiVOLO face age as target, TRAINING rows only,
200k rows, lam 10), only the encoder set changes. Measured on the CV holdout identities (holdout_ids(0)), which the fit
never sees: clip-level Pearson r between the predicted voice age and the identity's mean face age.
Rule (tailor_v11/PLAN.md): continue to agecon only if r rises by >= 0.02 over the current set (~0.85).
No dev/eval data is touched here.

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/voice_age.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
import seeds as SD  # noqa: E402
from tv1 import attrs as A  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
MEM = [f"{k}_{t}_flipb" for v in ("g_peg", "g_pemg") for t in SD.VARIANTS[v] for k in SD.KINDS]
SETS = {
    "current (r293, ecapa_sb, r34, aud24_l12)": A.RIDGE_VE,
    "+ ecapa2": (*A.RIDGE_VE, "ecapa2"),
    "+ ecapa2, redimnet2_b6, vb2_samr100ft": (*A.RIDGE_VE, "ecapa2", "redimnet2_b6", "vb2_samr100ft"),
}


def main() -> None:
    rows = []
    with snapshot(member_snapshot(MEM)):
        held = set(SP.holdout_ids(0))
        fr = D.rows_table("face")
        fr = fr[~fr.aug.to_numpy()]
        target = pd.Series(A.attr("face", "age", fr.source.to_numpy(), fr.sha1.to_numpy()),
                           index=fr.identity.to_numpy()).groupby(level=0).mean()
        for tag, enc in SETS.items():
            A.RIDGE_VE = enc  # fit_voice_age reads the module constant
            model = A.fit_voice_age(held)
            vb = D.bank("voice", enc)
            vr = vb.rows.reset_index(drop=True)
            y = target.reindex(vr.identity.to_numpy()).to_numpy()
            te = np.flatnonzero(vr.identity.isin(held).to_numpy() & ~vr.aug.to_numpy() & ~np.isnan(y))
            p = (np.asarray(vb.x[te], np.float64) - model["age_mu"]) @ model["age_w"] + model["age_b"]
            r = {"set": tag, "dim": vb.x.shape[1], "n_test_clips": len(te), "n_test_ids": vr.identity.iloc[te].nunique(),
                 "r": float(np.corrcoef(p, y[te])[0, 1]), "mae": float(np.abs(p - y[te]).mean())}
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "voice_age.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
