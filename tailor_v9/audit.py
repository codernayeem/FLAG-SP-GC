"""tailor_v9 step 0: noise audit of the TRAINING rows (CPU, training data only; dev/eval are never read).

Per row:
  face  cos_loo   cosine of the row's ArcFace r100 embedding to the mean of the OTHER face rows of its identity
  voice cos_loo   same with WeSpeaker r293; speech (s of VAD speech) and dur from the voice items table
Per identity: n rows, cohesion (median cos_loo) per modality, mean p_male of the face (MiVOLO) and voice (audeering)
rows, as tv1.data.identity_gender uses them.
Writes tailor_data/work/v9/{face_rows,voice_rows,ids}.parquet and prints a per-source summary.

python tailor_v9/audit.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tv1 import data as D

OUT = D.REPO / "tailor_data" / "work" / "v9"
ENC = {"face": "arcface_r100", "voice": "wespeaker_r293"}
GENDER = {"face": ("mivolo_v2", 1), "voice": ("audeering_age_gender", 2)}


def group(source: str) -> str:
    from tv2.train import group as g

    return g(source)


def loo_cos(x: np.ndarray, ident: np.ndarray) -> np.ndarray:
    """Cosine of each row to the mean of the other rows of its identity (NaN for identities with one row)."""
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-6)
    codes, inv = np.unique(ident, return_inverse=True)
    s = np.zeros((len(codes), x.shape[1]))
    np.add.at(s, inv, x)
    n = np.bincount(inv)
    rest = s[inv] - x
    out = (x * rest).sum(1) / np.linalg.norm(rest, axis=1).clip(1e-6)
    out[n[inv] < 2] = np.nan
    return out


def rows(modality: str) -> pd.DataFrame:
    rt = D.rows_table(modality)
    enc, (genc, col) = ENC[modality], GENDER[modality]
    parts = []
    for source, sub in rt.groupby("source", sort=False):
        sub = sub.copy()
        x = D.gather(source, enc, sub.sha1.to_numpy()).astype(np.float32)
        sub["cos_loo"] = loo_cos(x, sub.identity.to_numpy())
        if source in D.EXTERNAL:
            r = D.cache_index(source, genc).reindex(sub.sha1).to_numpy().astype(np.int64)
            sub["p_male"] = np.asarray(D.cache_emb(source, genc)[r][:, col], np.float32)
        else:
            sub["p_male"] = np.nan
        if modality == "voice":
            it = D._items(source, "voice").drop_duplicates("sha1").set_index("sha1")
            for c in ("speech", "dur"):
                sub[c] = it[c].reindex(sub.sha1).to_numpy() if c in it else np.nan
        parts.append(sub)
        print(f"{modality} {source}: {len(sub)} rows", flush=True)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fr, vr = rows("face"), rows("voice")
    fr.to_parquet(OUT / "face_rows.parquet", index=False)
    vr.to_parquet(OUT / "voice_rows.parquet", index=False)
    agg = {"n": ("sha1", "size"), "coh": ("cos_loo", "median"), "pm": ("p_male", "mean")}
    fi = fr.groupby("identity").agg(**agg).add_prefix("f_")
    vi = vr.groupby("identity").agg(**agg).add_prefix("v_")
    ids = fi.join(vi, how="outer")
    ids["source"] = pd.concat([fr, vr]).drop_duplicates("identity").set_index("identity").source.reindex(ids.index)
    ids["group"] = ids.source.map(group)
    ids.reset_index().to_parquet(OUT / "ids.parquet", index=False)

    fr["group"], vr["group"] = fr.source.map(group), vr.source.map(group)
    print("\nFACE rows: cos_loo (ArcFace r100) per group")
    print(fr.groupby("group").cos_loo.describe(percentiles=[0.01, 0.05, 0.1, 0.5]).round(3).to_string())
    print("share of face rows with cos_loo < 0.2 / < 0.3:")
    print(fr.groupby("group").cos_loo.agg(lambda s: f"{(s < 0.2).mean():.3f} / {(s < 0.3).mean():.3f}").to_string())
    print("\nVOICE rows: cos_loo (WeSpeaker r293) per group")
    print(vr.groupby("group").cos_loo.describe(percentiles=[0.01, 0.05, 0.1, 0.5]).round(3).to_string())
    print("share of voice rows with cos_loo < 0.2 / < 0.3, speech < 1.5 s:")
    print(vr.groupby("group").apply(lambda d: f"{(d.cos_loo < 0.2).mean():.3f} / {(d.cos_loo < 0.3).mean():.3f}, "
                                              f"{(d.speech < 1.5).mean():.3f}", include_groups=False).to_string())
    e = ids[ids.group != "flag"].dropna(subset=["f_pm", "v_pm"])
    conflict = (e.f_pm >= 0.5) != (e.v_pm >= 0.5)
    strong = conflict & ((e.f_pm - 0.5).abs() >= 0.25) & ((e.v_pm - 0.5).abs() >= 0.25)
    print("\nIDENTITIES (external): face/voice gender conflict (any / both confident), low cohesion")
    print(pd.DataFrame({"ids": e.groupby("group").size(), "conflict": conflict.groupby(e.group).mean().round(3),
                        "strong": strong.groupby(e.group).mean().round(3),
                        "f_coh_med": e.groupby("group").f_coh.median().round(3),
                        "v_coh_med": e.groupby("group").v_coh.median().round(3)}).to_string())


if __name__ == "__main__":
    main()
