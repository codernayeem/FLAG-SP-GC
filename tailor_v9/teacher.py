"""tailor_v9 filter T (fixed in advance): identities the reference model fits worst (small-loss rule, training rows only).

The teacher = the seeds of one trained run (holdout probes: v9_ref, trained without the CV held-out identities). For
every external training identity: face centroid fc and voice centroid vc of its projected rows (mean of L2 rows);
margin = cos(fc, vc) - mean of the 10 highest cos(fc, vc') over the other identities of the same gender (and the same
from the voice side; the two are averaged); averaged over seeds. T drops the bottom 10% of external identities by margin.
Writes tailor_data/work/v9/drop_T.parquet and teacher_margin.parquet. CPU.

python tailor_v9/teacher.py <run dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from tv1 import data as D
from tv1.train import project
from tv2.system import load_model, snapshot

W = D.REPO / "tailor_data" / "work" / "v9"
TOP = 10


def centroids(z: np.ndarray, ident: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes, inv = np.unique(ident, return_inverse=True)
    s = np.zeros((len(codes), z.shape[1]))
    np.add.at(s, inv, z)
    return codes, s / np.linalg.norm(s, axis=1, keepdims=True).clip(1e-8)


def margins(fc: np.ndarray, vc: np.ndarray, sex: np.ndarray) -> np.ndarray:
    sim = fc @ vc.T
    own = np.diag(sim).copy()
    out = np.zeros(len(own))
    for g in np.unique(sex):
        m = np.flatnonzero(sex == g)
        s = sim[np.ix_(m, m)]
        np.fill_diagonal(s, -np.inf)
        k = min(TOP, len(m) - 1)
        imp_f = -np.sort(-s, axis=1)[:, :k].mean(1)  # face -> other voices
        imp_v = -np.sort(-s, axis=0)[:k, :].mean(0)  # voice -> other faces
        out[m] = own[m] - 0.5 * (imp_f + imp_v)
    return out


def main(run: str) -> None:
    rd = Path(run)
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    torch.set_grad_enabled(False)
    with snapshot(cfg.get("rows_snapshot")):
        fb, vb = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
    fr, vr = fb.rows.reset_index(drop=True), vb.rows.reset_index(drop=True)
    fm, vm = fr.source.isin(D.EXTERNAL).to_numpy().copy(), vr.source.isin(D.EXTERNAL).to_numpy().copy()
    from tv1 import split as SP

    held = SP.holdout_ids(cfg.get("split_seed", 0)) if cfg.get("holdout", True) else set()  # never trained on
    fm &= ~fr.identity.isin(held).to_numpy()
    vm &= ~vr.identity.isin(held).to_numpy()
    ids = sorted(set(fr.identity[fm]) & set(vr.identity[vm]))
    fm &= fr.identity.isin(ids).to_numpy()
    vm &= vr.identity.isin(ids).to_numpy()
    sex = D.identity_gender().reindex(ids).to_numpy()
    acc = np.zeros(len(ids))
    seeds = sorted((rd / "models").glob("seed*.pt"))
    for ck in seeds:
        model = load_model(torch.load(ck, map_location="cpu", weights_only=False))
        zf = project(model.face, fb.x[np.flatnonzero(fm)])
        zv = project(model.voice, vb.x[np.flatnonzero(vm)])
        cf_ids, fc = centroids(zf, fr.identity.to_numpy()[fm])
        cv_ids, vc = centroids(zv, vr.identity.to_numpy()[vm])
        assert list(cf_ids) == ids and list(cv_ids) == ids
        acc += margins(fc, vc, sex)
        print(f"{ck.name}: done", flush=True)
    m = pd.DataFrame({"identity": ids, "margin": acc / len(seeds),
                      "source": fr.drop_duplicates("identity").set_index("identity").source.reindex(ids).to_numpy()})
    # the margin grows with how often an identity is sampled (few-identity groups are fitted better), so the bottom
    # 10% is taken WITHIN each sampling group (tv2.train groups + id_groups sa / savb); unused groups are skipped
    from tv2.train import group

    m["group"] = m.source.map(group)
    for g, f in (cfg["train"].get("id_groups") or {}).items():
        m.loc[m.identity.isin(set((D.REPO / f).read_text().split())), "group"] = g
    shares = cfg["train"].get("shares") or {}
    m = m[m.group.map(lambda g: shares.get(g, 0) > 0)]
    m.to_parquet(W / "teacher_margin.parquet", index=False)
    t = m[m.margin < m.groupby("group").margin.transform(lambda s: s.quantile(0.1))]
    print(f"by group: {t.group.value_counts().to_dict()} of {m.group.value_counts().to_dict()}")
    pd.DataFrame({"kind": "id", "source": t.source.to_numpy(), "key": t.identity.to_numpy()}).to_parquet(
        W / "drop_T.parquet", index=False)
    print(m.groupby("source").margin.describe(percentiles=[0.1, 0.5]).round(3).to_string())
    print(f"T: {len(t)} identities dropped; by source {t.source.value_counts().to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1])
