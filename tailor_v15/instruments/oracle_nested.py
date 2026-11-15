"""P0.3 INSTRUMENT (oracle_*): headroom of weighted member combinations fitted ON EVAL LABELS, honestly nested:
leave one eval identity out (pairs touching it by face or voice), fit logistic regression weights on the rest,
score the held identity's pairs (a pair touching two held identities gets the mean of its two predictions).
Scopes: global, per track, per cell (per cell = includes a language switch: insight only)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import read as R
import compose as C  # tailor_v13/compliant/compose.py (P032, AL618 member lists)

POOL = {"S": "S:", "M": "M:", "SA": "p2r1_sg_flag_sa", "peg": "S:peg", "siglip": "S:siglip", "wg0": "S:wg0",
        "mav": "S:mav", "s6k": "S:steps6k", "Sb1": "S:b1", "Mb1": "M:b1"}


def pool():
    X = {k: R.fam(v) for k, v in POOL.items()}
    X["p032blk"] = np.mean([R.fam(m) for m in C.P032], 0)
    X["al618blk"] = np.mean([R.fam(m) for m in C.AL618], 0)
    return pd.DataFrame(X)


def nested(X: pd.DataFrame, scope: str, C_=1.0) -> np.ndarray:
    e = R.ev()
    y = e.y.to_numpy()
    if scope == "global":
        grp = np.zeros(len(e), int)
    elif scope == "track":
        grp = (e.track == "gender").to_numpy().astype(int)
    else:
        grp = pd.factorize(e.track + e.lang)[0]
    Z = ((X - X.mean()) / X.std()).to_numpy()
    out = np.zeros(len(e))
    cnt = np.zeros(len(e))
    for i in sorted(e.fc.unique()):
        hold = ((e.fc == i) | (e.vf == i)).to_numpy()
        for g in np.unique(grp):
            tr = ~hold & (grp == g)
            te = hold & (grp == g)
            if te.sum() == 0:
                continue
            lr = LogisticRegression(C=C_, max_iter=2000).fit(Z[tr], y[tr])
            out[te] += lr.decision_function(Z[te])
            cnt[te] += 1
    return out / cnt


def insample(X, scope):
    e = R.ev()
    y = e.y.to_numpy()
    grp = {"global": np.zeros(len(e), int), "track": (e.track == "gender").to_numpy().astype(int),
           "cell": pd.factorize(e.track + e.lang)[0]}[scope]
    Z = ((X - X.mean()) / X.std()).to_numpy()
    out = np.zeros(len(e))
    for g in np.unique(grp):
        m = grp == g
        out[m] = LogisticRegression(max_iter=2000).fit(Z[m], y[m]).decision_function(Z[m])
    return out


if __name__ == "__main__":
    X = pool()
    ref = (X.S + X.M).to_numpy() / 2
    rows = [{"cand": "ref sg+mlp", **R.reading(ref)}, {"cand": "plain mean of pool", **R.reading(X.mean(1).to_numpy(), ref)}]
    for sc in ("global", "track", "cell"):
        rows.append({"cand": f"oracle in-sample {sc}", **R.reading(insample(X, sc), ref)})
        rows.append({"cand": f"oracle nested {sc}", **R.reading(nested(X, sc), ref)})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["jk_lo", "jk_hi"]).to_string(index=False))
    df.to_csv(R.HERE / "oracle_nested.csv", index=False)
