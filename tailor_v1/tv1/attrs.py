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


RIDGE_VE = ("wespeaker_r293", "ecapa_sb", "wespeaker_r34", "aud24_l12")


def fit_voice_age(held: set[str], n: int = 200000, lam: float = 10.0) -> dict[str, np.ndarray]:
    """Ridge from voice embeddings (RIDGE_VE) to the identity's mean MiVOLO face age, on TRAINING rows only
    (2026-10-09: held-out clip r 0.85 vs 0.77 for the audeering age output)."""
    import pandas as pd

    from tv1.data import bank, rows_table

    fr = rows_table("face")
    fr = fr[~fr.identity.isin(held) & ~fr.aug.to_numpy()]
    target = pd.Series(attr("face", "age", fr.source.to_numpy(), fr.sha1.to_numpy()), index=fr.identity.to_numpy())
    target = target.groupby(level=0).mean()
    vb = bank("voice", RIDGE_VE)
    vr = vb.rows.reset_index(drop=True)
    y = target.reindex(vr.identity.to_numpy()).to_numpy()
    ok = np.flatnonzero(~np.isnan(y) & ~vr.identity.isin(held).to_numpy() & ~vr.aug.to_numpy())
    pick = np.sort(np.random.default_rng(0).choice(ok, size=min(n, len(ok)), replace=False))
    x = np.asarray(vb.x[pick], np.float64)
    mu, ym = x.mean(0), y[pick].mean()
    xc = x - mu
    w = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ (y[pick] - ym))
    return {"age_w": w.astype(np.float32), "age_mu": mu.astype(np.float32), "age_b": np.float32(ym)}


def voice_age_ridge(vsrc, vsha, model: dict) -> np.ndarray:
    from tv1.data import features

    out = np.zeros(len(vsha), np.float32)
    for src in np.unique(vsrc):
        m = vsrc == src
        out[m] = (features(src, list(RIDGE_VE), vsha[m]) - model["age_mu"]) @ model["age_w"] + model["age_b"]
    return out


def age_confidence(vsrc, vsha, calib: tuple[float, float], calib24: tuple[float, float], model: dict,
                   s0: float) -> np.ndarray:
    """1 / (1 + (sv / s0)^2) per voice, sv = std of the audeering 6-layer and 24-layer voice ages (each with its
    training-identity linear map) and the ridge voice age (tailor_v10 step 5); 1 where no estimate exists."""
    vsrc, vsha = np.asarray(vsrc), np.asarray(vsha)
    v = np.stack([calib[0] + calib[1] * attr("voice", "age", vsrc, vsha),
                  calib24[0] + calib24[1] * attr("voice", "age24", vsrc, vsha),
                  voice_age_ridge(vsrc, vsha, model)]).astype(np.float64)
    ok = np.isfinite(v).sum(0)
    sv = np.zeros(v.shape[1])
    if (ok > 0).any():
        sv[ok > 0] = np.nanstd(v[:, ok > 0], 0)
    return 1.0 / (1.0 + (sv / s0) ** 2)


def age_agreement(fsrc, fsha, vsrc, vsha, calib: tuple[float, float], voice_age: str = "age",
                  model: dict | None = None) -> np.ndarray:
    """-|face age - calibrated voice age| / 10 per pair (voice_age 'ridge': the learned regressor, already on the
    face-age scale)."""
    fa = attr("face", "age", fsrc, fsha)
    if voice_age == "ridge":
        va = voice_age_ridge(np.asarray(vsrc), np.asarray(vsha), model)
    else:
        a0, b = calib
        va = a0 + b * attr("voice", voice_age, vsrc, vsha)
    return np.nan_to_num(-np.abs(fa - va) / 10.0)
