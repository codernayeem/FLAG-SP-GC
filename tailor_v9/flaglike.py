"""tailor_v9 step 2: FLAG-likeness of external training identities (training data only; dev/eval never read).

A logistic regression separates FLAG train rows (target domain; the CV held-out FLAG identities are left out) from
external training rows, per modality: faces on PE-Core L/14, voices on WeSpeaker r293 (L2 embeddings). Each external
identity gets the mean decision value of its rows per modality, z-scored over identities; score = mean of the face and
voice z (one modality if the other is missing). Candidates: identities of the groups the p024 recipe samples
(vox2dev, voxblink2 in snapshot s2, vox2test, mavv1). Writes tailor_data/work/idsets/v9_flaglike_top2000.txt (fixed N)
and v9_random2000.txt (control: random candidates, same count per source group), plus the score table.
Leave-identity-out AUC of each classifier is printed (5 folds over FLAG identities).

python tailor_v9/flaglike.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from tv1 import data as D
from tv1 import split as SP
from tv2.system import snapshot
from tv2.train import group

W = D.REPO / "tailor_data" / "work"
ENC = {"face": "pe_core_l14", "voice": "wespeaker_r293"}
SNAP = {"voxblink2": {"voice": 32326, "face": 32569}}
GROUPS = {"vox2dev", "voxblink2", "vox2test", "mavv1"}
N, NEG, SEED = 2000, 60000, 9


def embed(rt: pd.DataFrame, enc: str) -> np.ndarray:
    return np.concatenate([D.gather(s, enc, sub.sha1.to_numpy()) for s, sub in rt.groupby("source", sort=False)]), \
        pd.concat([sub for _, sub in rt.groupby("source", sort=False)])


def modality_scores(modality: str, held: set[str], rng) -> pd.Series:
    with snapshot(SNAP):
        rt = D.rows_table(modality)
    rt = rt[~rt.aug.to_numpy() & ~rt.identity.isin(held).to_numpy()]
    pos = rt[rt.source == "challenge"]
    ext = rt[rt.source.map(group).isin(GROUPS)]
    neg = ext.sample(n=min(NEG, len(ext)), random_state=rng)
    xp, pos = embed(pos, ENC[modality])
    xn, neg = embed(neg, ENC[modality])
    x = np.concatenate([xp, xn])
    y = np.r_[np.ones(len(xp)), np.zeros(len(xn))]
    ids = np.r_[pos.identity.to_numpy(), neg.identity.to_numpy()]
    # leave-identity-out check on the FLAG side (negatives split at random)
    flag_ids = np.unique(pos.identity)
    fold = {i: k % 5 for k, i in enumerate(rng.permutation(flag_ids))}
    f = np.array([fold.get(i, -1) for i in ids])
    f[f < 0] = rng.randint(0, 5, (f < 0).sum())
    auc = []
    for k in range(5):
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(x[f != k], y[f != k])
        auc.append(roc_auc_score(y[f == k], clf.decision_function(x[f == k])))
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(x, y)
    print(f"{modality}: {len(xp)} FLAG rows ({len(flag_ids)} ids) vs {len(xn)} external; leave-identity-out AUC "
          f"{np.mean(auc):.3f} ({' '.join(f'{a:.3f}' for a in auc)})", flush=True)
    xe, ext = embed(ext, ENC[modality])
    d = pd.Series(clf.decision_function(xe), index=ext.identity.to_numpy()).groupby(level=0).mean()
    return (d - d.mean()) / d.std()


def main() -> None:
    rng = np.random.RandomState(SEED)
    held = SP.holdout_ids(0)  # never seen by the classifier (CV test identities), also for the full systems
    zf, zv = modality_scores("face", held, rng), modality_scores("voice", held, rng)
    t = pd.DataFrame({"z_face": zf, "z_voice": zv})
    t["score"] = t[["z_face", "z_voice"]].mean(axis=1)
    src = pd.concat([D.rows_table(m).drop_duplicates("identity").set_index("identity").source for m in ("face", "voice")])
    t["source"] = src[~src.index.duplicated()].reindex(t.index)
    t["group"] = t.source.map(group)
    sa = set((W / "idsets" / "vox2dev_southasia.txt").read_text().split())
    savb = set((W / "idsets" / "vb2_southasia_s2.txt").read_text().split())
    t["region"] = np.where(t.index.isin(sa), "sa", np.where(t.index.isin(savb), "savb", "other"))
    t = t.sort_values("score", ascending=False)
    t.rename_axis("identity").reset_index().to_parquet(W / "v9" / "flaglike_scores.parquet", index=False)
    top = t.head(N)
    (W / "idsets" / f"v9_flaglike_top{N}.txt").write_text("\n".join(top.index) + "\n")
    ctrl = pd.concat([t[t.group == g].sample(n=k, random_state=rng) for g, k in top.group.value_counts().items()])
    (W / "idsets" / f"v9_random{N}.txt").write_text("\n".join(ctrl.index) + "\n")
    print(f"\n{len(t)} candidate identities; corr(z_face, z_voice) = {t.z_face.corr(t.z_voice):.3f}")
    print("top 2000 by group:", top.group.value_counts().to_dict())
    print("top 2000 by region:", top.region.value_counts().to_dict(), " all:", t.region.value_counts().to_dict())
    print("control by group:", ctrl.group.value_counts().to_dict(), " region:", ctrl.region.value_counts().to_dict())


if __name__ == "__main__":
    main()
