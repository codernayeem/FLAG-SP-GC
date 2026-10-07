"""Per-row raw attributes (age, P(male)) for faces and voices from the attribute caches.

face: MiVOLO v2 age + P(male), InsightFace age; voice: audeering age (years) + P(male).
Pure per-file predictions from fixed pretrained models: no test statistics.
"""

from __future__ import annotations

import numpy as np

from tv1.data import cache_emb, cache_index

COLS = {
    "face": {"age": ("mivolo_v2", 0), "age2": ("insightface_genderage", 1), "pm": ("mivolo_v2", 1)},
    # audeering age output is in [0, 1] (x100 = years)
    "voice": {"age": ("audeering_age_gender", 0), "pm": ("audeering_age_gender", 2),
              "age24": ("aud24_age_gender", 0), "pm24": ("aud24_age_gender", 2)},
}


def attr(modality: str, name: str, sources: np.ndarray, sha1: np.ndarray) -> np.ndarray:
    enc, col = COLS[modality][name]
    out = np.full(len(sha1), np.nan, np.float32)
    for src in np.unique(sources):
        m = sources == src
        rows = cache_index(src, enc).reindex(sha1[m]).to_numpy()
        ok = ~np.isnan(rows.astype(float))
        r = rows[ok].astype(np.int64)
        o = np.argsort(r)
        v = np.empty(len(r), np.float32)
        v[o] = cache_emb(src, enc)[r[o], col]
        sub = np.full(m.sum(), np.nan, np.float32)
        sub[ok] = v
        out[m] = sub
    return out


def age_calibration(held: set[str], per_id: int = 20, voice_age: str = "age") -> tuple[float, float]:
    """Linear map voice age -> face age, fitted on per-identity mean ages of TRAINING identities only."""
    import pandas as pd

    from tv1.data import rows_table

    means = []
    for mod in ("face", "voice"):
        rt = rows_table(mod)
        tr = rt[~rt.identity.isin(held)].sample(frac=1, random_state=0).groupby("identity").head(per_id)
        a = attr(mod, "age" if mod == "face" else voice_age, tr.source.to_numpy(), tr.sha1.to_numpy())
        means.append(pd.Series(a, index=tr.identity.to_numpy()).groupby(level=0).mean())
    fm, vm = means
    j = fm.index.intersection(vm.index)
    b, a0 = np.polyfit(vm[j].to_numpy(), fm[j].to_numpy(), 1)
    return float(a0), float(b)


def age_agreement(fsrc, fsha, vsrc, vsha, calib: tuple[float, float], voice_age: str = "age") -> np.ndarray:
    """-|face age - calibrated voice age| / 10 per pair."""
    a0, b = calib
    fa = attr("face", "age", fsrc, fsha)
    va = a0 + b * attr("voice", voice_age, vsrc, vsha)
    return np.nan_to_num(-np.abs(fa - va) / 10.0)
