"""Regularised CCA between face and voice blocks, fit on identity means (train + external ids)."""
import numpy as np
from scipy.linalg import eigh

import heads
import lib


def fit_cca(Xf, Xv, y, k=64, reg=0.1, level="mean"):
    if level == "mean":
        ids = np.unique(y)
        Xf = np.stack([Xf[y == i].mean(0) for i in ids])
        Xv = np.stack([Xv[y == i].mean(0) for i in ids])
    mf, mv = Xf.mean(0), Xv.mean(0)
    A, B = Xf - mf, Xv - mv
    n = len(A)
    Caa = A.T @ A / n
    Cbb = B.T @ B / n
    Cab = A.T @ B / n
    Caa += reg * np.trace(Caa) / len(Caa) * np.eye(len(Caa))
    Cbb += reg * np.trace(Cbb) / len(Cbb) * np.eye(len(Cbb))
    # whiten
    ea, Ua = eigh(Caa)
    eb, Ub = eigh(Cbb)
    Wa = Ua @ np.diag(ea ** -0.5) @ Ua.T
    Wb = Ub @ np.diag(eb ** -0.5) @ Ub.T
    U, s, Vt = np.linalg.svd(Wa @ Cab @ Wb)
    Pf = Wa @ U[:, :k]
    Pv = Wb @ Vt.T[:, :k]
    return dict(mf=mf, mv=mv, Pf=Pf, Pv=Pv, s=s[:k])


def score(m, f, v, power=0.0):
    zf = (f - m["mf"]) @ m["Pf"] * m["s"] ** power
    zv = (v - m["mv"]) @ m["Pv"] * m["s"] ** power
    return (lib.l2n(zf) * lib.l2n(zv)).sum(1)


def run_cca(cfg: heads.Cfg, k=64, reg=0.1, level="mean", power=0.0, data=None):
    d = data or heads.Data(cfg)
    m = fit_cca(d.Xf.astype(np.float64), d.Xv.astype(np.float64), d.y, k, reg, level)
    out = {}
    for name, stem, _ in lib.LISTS:
        f, v = d.dev(stem)
        out[name] = score(m, f, v, power)
    return out, d
