"""tailor_v9 step 1: the data filters, fixed before any training run (from tailor_v9/audit.py, training rows only).

External sources only (FLAG's 70 identities are the target domain and stay untouched). Each filter writes
tailor_data/work/v9/drop_<NAME>.parquet (kind face|voice|id, source, key) for tv2.train `train.drop`:
  F1   face rows with cos_loo < 0.3 (ArcFace r100 to the identity's other rows)
  F2   face rows in the bottom 10% of their identity (identities with >= 5 face rows)
  V1   voice rows with cos_loo < 0.3 (WeSpeaker r293)
  V2   voice rows in the bottom 10% of their identity (>= 5 voice rows)
  S1   voice rows with < 1.5 s of VAD speech;  S2: < 2.0 s
  G    identities whose mean face p_male (MiVOLO) and mean voice p_male (audeering) are on opposite sides of 0.5
  CV   identities in the bottom 10% of voice cohesion (median cos_loo) among external identities;  CF: face cohesion
  FVS  F1 + V1 + S1;  ALL: F1 + V1 + S1 + G
  RV   control: random voice rows, the same count per source as S1;  RF: random face rows, as F1
  RID  control: random identities, the same count per source as G
python tailor_v9/filters.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tv1 import data as D

W = D.REPO / "tailor_data" / "work" / "v9"
SEED = 9


def rows_of(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    return pd.DataFrame({"kind": kind, "source": df.source.to_numpy(), "key": df.sha1.to_numpy()})


def ids_of(ids, src: pd.Series) -> pd.DataFrame:
    ids = list(ids)
    return pd.DataFrame({"kind": "id", "source": src.reindex(ids).to_numpy(), "key": ids})


def bottom_within(df: pd.DataFrame, q: float, min_rows: int) -> pd.DataFrame:
    n = df.groupby("identity").cos_loo.transform("size")
    t = df.groupby("identity").cos_loo.transform(lambda s: s.quantile(q))
    return df[(n >= min_rows) & (df.cos_loo < t)]


def random_like(df: pd.DataFrame, like: pd.DataFrame, rng) -> pd.DataFrame:
    want = like.source.value_counts()
    return pd.concat([df[df.source == s].sample(n=int(k), random_state=rng) for s, k in want.items()])


def main() -> None:
    fr = pd.read_parquet(W / "face_rows.parquet")
    vr = pd.read_parquet(W / "voice_rows.parquet")
    ids = pd.read_parquet(W / "ids.parquet").set_index("identity")
    ext = lambda d: d[d.source.isin(D.EXTERNAL)]  # noqa: E731
    fr, vr = ext(fr), ext(vr)
    ids = ids[ids.source.isin(D.EXTERNAL)]
    src = ids.source
    rng = np.random.RandomState(SEED)
    out = {
        "F1": rows_of(fr[fr.cos_loo < 0.3], "face"),
        "F2": rows_of(bottom_within(fr, 0.1, 5), "face"),
        "V1": rows_of(vr[vr.cos_loo < 0.3], "voice"),
        "V2": rows_of(bottom_within(vr, 0.1, 5), "voice"),
        "S1": rows_of(vr[vr.speech < 1.5], "voice"),
        "S2": rows_of(vr[vr.speech < 2.0], "voice"),
    }
    both = ids.dropna(subset=["f_pm", "v_pm"])
    out["G"] = ids_of(both.index[(both.f_pm >= 0.5) != (both.v_pm >= 0.5)], src)
    for name, col in (("CV", "v_coh"), ("CF", "f_coh")):
        c = ids[col].dropna()
        out[name] = ids_of(c.index[c < c.quantile(0.1)], src)
    out["FVS"] = pd.concat([out["F1"], out["V1"], out["S1"]]).drop_duplicates()
    out["ALL"] = pd.concat([out["FVS"], out["G"]]).drop_duplicates()
    out["RV"] = rows_of(random_like(vr, out["S1"], rng), "voice")
    out["RF"] = rows_of(random_like(fr, out["F1"], rng), "face")
    g = out["G"]
    out["RID"] = ids_of(pd.concat([pd.Series(ids.index[ids.source == s]).sample(n=int(k), random_state=rng)
                                   for s, k in g.source.value_counts().items()]), src)
    for name, d in out.items():
        d.to_parquet(W / f"drop_{name}.parquet", index=False)
        by = d.groupby(["kind", "source"]).size()
        vb = {k: int(v) for k, v in by.items() if k[1] in ("voxblink2",)}
        print(f"{name:4s} {len(d):7d} entries; " + ", ".join(f"{k}={int(v)}" for k, v in d.kind.value_counts().items())
              + f"; voxblink2 {vb}")


if __name__ == "__main__":
    main()
