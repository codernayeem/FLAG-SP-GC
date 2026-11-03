"""tailor_v10 step 4 probe: how much voice information beyond gender and age a face feature set carries
(plan and rule: tailor_v10/NOTES.md step 4). CPU. Reads training faces/voices and the CV trials only (no dev).

Kernel ridge from face identity means to voice identity means (training identities of the screening subset), lambda
chosen on an 80/20 identity split; score = cosine(predicted voice, centred trial voice) on the flag/MAV CV cells.

TV_ROOT=tailor_v7/x8 python tailor_v10/screen.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from errors import P027  # noqa: E402
from flag.metrics import eer  # noqa: E402
from screen_extract import CANDS, OUT as SCREEN  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import score as S  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.family import member_snapshot  # noqa: E402
from tv2.system import snapshot  # noqa: E402

P024 = ["facenet", "arcface_r100", "clip_vitl14", "vggface_fc7", "farl_b16", "clip_vith14"]
P027F = P024 + ["pe_core_g14", "pe_core_l14", "metaclip2_vith14"]
VOICE = ["wespeaker_r293", "vb2_samr100ft"]
LAMBDAS = [0.01, 0.1, 1.0, 10.0]
G_CELLS = ["flag_heard/gender", "mav_heard/gender", "mav_unheard/gender"]


class _Rows:
    def __init__(self, rows):
        self.rows = rows


def block(sub: pd.DataFrame, enc: str) -> np.ndarray:
    if enc in CANDS:
        x = np.load(SCREEN / enc / "emb.npy").astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    out = np.zeros((len(sub), 0), np.float32)
    parts = {}
    for src, g in sub.groupby("source", sort=False):
        parts[src] = (g.index.to_numpy(), D.gather(src, enc, g.sha1.to_numpy()))
    d = next(iter(parts.values()))[1].shape[1]
    out = np.zeros((len(sub), d), np.float32)
    for idx, x in parts.values():
        out[idx] = x
    return out


def voice_feats(src: np.ndarray, sha: np.ndarray) -> np.ndarray:
    out = np.zeros((len(sha), 0), np.float32)
    blocks = []
    for e in VOICE:
        b = np.zeros((len(sha), 0), np.float32)
        for s in np.unique(src):
            m = src == s
            x = D.gather(s, e, sha[m])
            if b.shape[1] == 0:
                b = np.zeros((len(sha), x.shape[1]), np.float32)
            b[m] = x
        blocks.append(b / np.sqrt(len(VOICE)))
    return np.concatenate(blocks, 1) if blocks else out


def id_means(x: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, inv = np.unique(ids, return_inverse=True)
    m = np.zeros((len(u), x.shape[1]), np.float64)
    np.add.at(m, inv, x)
    return u, m / np.bincount(inv)[:, None]


def ridge_eer(F, V, gen, lam):
    """Within-gender identity-level EER of kernel ridge F -> V on an inner 80/20 split (lambda selection)."""
    rng = np.random.default_rng(0)
    va = rng.random(len(F)) < 0.2
    mf, mv = F[~va].mean(0), V[~va].mean(0)
    Ft, Vt = F[~va] - mf, V[~va] - mv
    K = Ft @ Ft.T
    A = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Vt)
    P = (F[va] - mf) @ Ft.T @ A
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    Q = V[va] - mv
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    s = P @ Q.T
    same = gen[va][:, None] == gen[va][None, :]
    y = np.eye(len(s), dtype=bool)
    return 100 * eer(y[same].astype(int), s[same])


def main() -> None:
    sub = pd.read_parquet(SCREEN / "subset.parquet")
    with snapshot(member_snapshot(P027)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face").reset_index(drop=True), D.rows_table("voice").reset_index(drop=True)
        gsex = D.identity_gender()
        # training voices: up to 20 per training identity of the subset
        tid = set(sub.identity[sub.part == "train"])
        tv = vr[vr.identity.isin(tid) & ~vr.aug].sample(frac=1.0, random_state=0).groupby("identity").head(20)
        V_ids, V = id_means(voice_feats(tv.source.to_numpy(), tv.sha1.to_numpy()), tv.identity.to_numpy())
        # CV trials of the flag/MAV cells
        m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
        cell, fidx, vidx, lab = trials.cell[m], trials.face[m], trials.voice[m], trials.label[m]
        sc = S.Scorer({"age_agree": {"w": 1.0}}, None, _Rows(fr), _Rows(vr), None, held)
        trk = np.array([c.split("/")[1] for c in cell])
        gap = -10.0 * sc.age(np.zeros(len(cell)), fr.source.to_numpy()[fidx], fr.sha1.to_numpy()[fidx],
                             vr.source.to_numpy()[vidx], vr.sha1.to_numpy()[vidx], trk)
    tvx = voice_feats(vr.source.to_numpy()[vidx], vr.sha1.to_numpy()[vidx])
    key = pd.MultiIndex.from_frame(sub[["source", "sha1"]])
    trow = key.get_indexer(pd.MultiIndex.from_arrays([fr.source.to_numpy()[fidx], fr.sha1.to_numpy()[fidx]]))
    assert (trow >= 0).all()
    tr = (sub.part == "train").to_numpy()
    gcell = np.isin(cell, G_CELLS)
    matched = gcell & ((lab == 1) | (gap <= 5.0))
    print(f"trials {len(cell)}; gender cells {gcell.sum()}; matched set {matched.sum()} "
          f"({(matched & (lab == 0)).sum()} negatives)", flush=True)

    cache: dict[str, np.ndarray] = {}

    def feats(encs):
        for e in encs:
            if e not in cache:
                cache[e] = block(sub, e)
        return np.concatenate([cache[e] / np.sqrt(len(encs)) for e in encs], 1)

    def probe(name, encs):
        X = feats(encs).astype(np.float64)
        f_ids, F = id_means(X[tr], sub.identity.to_numpy()[tr])
        j = pd.Index(V_ids).get_indexer(f_ids)
        ok = j >= 0
        F, Vt, f_ids = F[ok], V[j[ok]], f_ids[ok]
        gen = gsex.reindex(f_ids).fillna("?").to_numpy()
        inner = {lam: ridge_eer(F, Vt, gen, lam) for lam in LAMBDAS}
        lam = min(inner, key=inner.get)
        mf, mv = F.mean(0), Vt.mean(0)
        Fc, Vc = F - mf, Vt - mv
        K = Fc @ Fc.T
        A = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Vc)
        uf = np.unique(trow)
        P = np.zeros((len(sub), Vc.shape[1]))
        P[uf] = (X[uf] - mf) @ Fc.T @ A
        p = P[trow]
        q = tvx - mv
        s = (p * q).sum(1) / np.linalg.norm(p, axis=1) / np.linalg.norm(q, axis=1)
        r = {"set": name, "lambda": lam, "inner": inner[lam],
             **{c: 100 * eer(lab[cell == c], s[cell == c]) for c in np.unique(cell)}}
        r["g_mean"] = np.mean([r[c] for c in G_CELLS])
        r["matched"] = 100 * eer(lab[matched], s[matched])
        print(f"{name:28s} lam {lam:5} matched {r['matched']:.2f}  g_mean {r['g_mean']:.2f}  "
              f"flag_g {r['flag_heard/gender']:.2f} mavU_g {r['mav_unheard/gender']:.2f}", flush=True)
        return r

    cands = [c for c in CANDS if (SCREEN / c / "emb.npy").exists()]
    rows = [probe("p024 set", P024), probe("p024 + pe_core_g14", P024 + ["pe_core_g14"]),
            probe("p027 set (base)", P027F)]
    rows += [probe(f"base + {c}", P027F + [c]) for c in cands]
    rows += [probe(e, [e]) for e in ["clip_vitl14", "clip_vith14", "farl_b16", "pe_core_l14", "pe_core_g14", "metaclip2_vith14"] + cands]
    res = pd.DataFrame(rows)
    res.to_csv(D.REPO / "tailor_v10" / "runs" / "screen.csv", index=False)
    base = res.set_index("set").loc["p027 set (base)"]
    trust = res.set_index("set").loc["p024 + pe_core_g14", "matched"] < res.set_index("set").loc["p024 set", "matched"]
    print(f"\ntrust check (PE-Core G lowers matched EER over the p024 set): {trust}")
    for c in cands:
        r = res.set_index("set").loc[f"base + {c}"]
        dm, dg = r.matched - base.matched, r.g_mean - base.g_mean
        print(f"{c}: matched {dm:+.2f}, g_mean {dg:+.2f} -> {'PASS' if trust and dm <= -0.5 and dg <= -0.3 else 'no'}")


if __name__ == "__main__":
    main()
