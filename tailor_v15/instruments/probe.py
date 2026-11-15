"""P0.7: English-vs-other probe on frozen voice embeddings, TRAINING voices only (rows_table english flag; FLAG
challenge voices are English; no Bengali anywhere in the bank). Logistic regression on the speaker-encoder combo
(L2 per block). Balanced sample per (english) class, identity-disjoint 80/20 check on training rows; then the share
of eval voices called English per list language. Output: tailor_data/work/v15/probe_lr.npz (weights), probe.csv."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import read as R
from tv1 import data as D
from tv2.train import group

import os
ENC = tuple(os.environ.get("ENC", "wespeaker_r293,ecapa_sb,wespeaker_r34,vb2_samr100ft").split(","))


def blocks_l2(x, dims):
    out, a = [], 0
    for d in dims:
        y = x[:, a:a + d]
        out.append(y / np.linalg.norm(y, axis=1, keepdims=True).clip(1e-8))
        a += d
    return np.concatenate(out, 1)


def main():
    b = D.bank("voice", ENC)
    r = b.rows.reset_index(drop=True)
    keep = ~r.aug.to_numpy()
    rng = np.random.default_rng(0)
    idx = []
    for en in (True, False):
        c = np.flatnonzero(keep & (r.english.to_numpy() == en))
        idx.append(rng.choice(c, min(40000, len(c)), replace=False))
    idx = np.sort(np.concatenate(idx))
    x = np.asarray(b.x[idx], np.float32)
    dims = [D.features("lists_eval", [e], R.ev().voice_sha1.unique()[:2]).shape[1] for e in ENC]
    x = blocks_l2(x, dims)
    y = r.english.to_numpy()[idx]
    ids = r.identity.to_numpy()[idx]
    u = pd.Series(ids).map(lambda s: hash(s) % 5).to_numpy()
    tr = u != 0
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(x[tr], y[tr])
    acc_ho = (lr.predict(x[~tr]) == y[~tr]).mean()
    src = r.source.map(group).to_numpy()[idx]
    per_src = pd.DataFrame({"src": src[~tr], "ok": lr.predict(x[~tr]) == y[~tr], "en": y[~tr]}).groupby(["src", "en"]).ok.mean()
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(x, y)
    e = R.ev()
    vu = e.drop_duplicates("voice_sha1")
    xe = blocks_l2(D.features("lists_eval", list(ENC), vu.voice_sha1.to_numpy()).astype(np.float32), dims)
    p = lr.predict_proba(xe)[:, 1]
    res = pd.DataFrame({"lang": vu.lang.to_numpy(), "p_en": p}).groupby("lang").p_en.agg(
        ["mean", lambda s: (s > 0.5).mean(), "min", "max"])
    print(f"held-out identity accuracy on training rows {acc_ho:.3f}")
    print(per_src.round(3).to_string())
    print(res.round(3).to_string())
    np.savez(R.REPO / f"tailor_data/work/v15/probe_lr_{len(ENC)}{ENC[0]}.npz", coef=lr.coef_, intercept=lr.intercept_, dims=dims)
    pd.DataFrame({"voice_sha1": vu.voice_sha1.to_numpy(), "lang": vu.lang.to_numpy(), "p_en": p}).to_parquet(
        R.REPO / f"tailor_data/work/v15/probe_eval_{len(ENC)}{ENC[0]}.parquet")
    res.to_csv(R.HERE / "probe.csv")


if __name__ == "__main__":
    main()
