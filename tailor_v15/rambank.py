"""In-RAM fallback for tv1.data.bank (11-15 13:20). When the disk guard refuses a cache write (C: at the 30 GB floor:
the WSL disk lives on C: and does not shrink when files are deleted inside it), build the same Bank in memory instead
of on disk: same rows_table, same features per source, same float16, nothing written. Built banks are kept for the
process. Import before calling tv1.data.bank (snapmember.py, freeze15s.sh)."""
import numpy as np

from tv1 import data as D

_orig = D.bank
_mem: dict = {}


def bank(modality: str, encoders: tuple[str, ...]) -> D.Bank:
    try:
        return _orig(modality, encoders)
    except RuntimeError as e:
        if "needs" not in str(e) or "free" not in str(e):
            raise
    rt = D.rows_table(modality)
    key = (modality, tuple(encoders), len(rt), tuple(rt.source.value_counts().sort_index().items()))
    if key not in _mem:
        dim = D.features(rt.source.iloc[0], list(encoders), rt.sha1.to_numpy()[:1]).shape[1]
        x = np.empty((len(rt), dim), np.float16)
        for source, sub in rt.groupby("source", sort=False):
            idx = sub.index.to_numpy()
            assert (np.diff(idx) == 1).all(), "rows_table must be contiguous per source"
            for a in range(0, len(idx), 50000):
                x[idx[a]: idx[a] + len(idx[a: a + 50000])] = D.features(source, list(encoders),
                                                                          sub.sha1.to_numpy()[a: a + 50000])
        print(f"  rambank: {modality} {'+'.join(encoders)} {x.shape} in RAM (disk guard)")
        for k in [k for k in _mem if k[0] == modality]:  # one bank per modality in RAM at a time
            del _mem[k]
        _mem[key] = D.Bank(x, rt)
    return _mem[key]


D.bank = bank
