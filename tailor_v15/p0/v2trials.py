"""PLAN_V step 4 (11-17): eval-like trial lists (V2) from HELD-OUT TRAINING identities (tv1.split.holdout_ids(0),
members' rows snapshot). USER 11-17: built from TRAINING data and the task description only, never from the dev set
(its labels, pseudo-labels or list statistics); variants are chosen later by their regret on the eval estimator.
Each list has K identities (variant), about half positive pairs, a face is used about once, unique voices / pairs =
0.62 (the FLAG training pair list: 6,485 pairs over 4,029 wavs); gender lists draw negatives of the same sex as the
voice (task description). Positives prefer a face of the same video as the voice (eval positives come from one
clip); FLAG rows carry no video id, so FLAG positives use any face of the identity.
Cells: v2_<domain>_<heard|unheard>_l<k>/<track>; heard = English speech, unheard = non-English speech (never
Bengali; none is in the training pool). Domains: flag, mav (v1-v3), vox (VoxCeleb2 dev), vb2 (VoxBlink2, South Asian).
usage: v2trials.py NAME K SAMEVIDEO(0|1)   (K = 0: one list of all ids of the domain)
Writes tailor_data/work/v15/val/trials/NAME.parquet: cell, face_source, face_sha1, voice_source, voice_sha1, label."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from tv1 import data as D, split as SP  # noqa: E402
from tv2.system import snapshot  # noqa: E402

UV = 4029 / 6485  # unique voices per pair, FLAG training pairs
OUT = D.REPO / "tailor_data/work/v15/val/trials"


def dom(s):
    if s == "voxblink2":
        return "vb2"
    return SP._domain(s)


def main(name, K, samevid):
    LISTS, NPOS = (1, 2000) if K == 0 else (20, 100)
    rng = np.random.default_rng(2027)
    with snapshot({"voxblink2": {"voice": 32326, "face": 32569}}):
        held = SP.holdout_ids(0, None)
        g = D.identity_gender()
        fr, vr = D.rows_table("face"), D.rows_table("voice")
    fr = fr[fr.identity.isin(held) & ~fr.aug].assign(dom=lambda d: d.source.map(dom))
    vr = vr[vr.identity.isin(held) & ~vr.aug].assign(dom=lambda d: d.source.map(dom))
    rows = []
    for d in ("flag", "mav", "vox", "vb2"):
        for cond, eng in (("heard", True), ("unheard", False)):
            v = vr[(vr.dom == d) & (vr.english == eng)]
            f = fr[(fr.dom == d) & fr.identity.isin(set(v.identity))]
            ids = np.array(sorted(set(v.identity) & set(f.identity)))
            k_ = len(ids) if K == 0 else K
            if len(ids) < max(k_, 2):
                print(f"skip {d} {cond}: {len(ids)} ids"); continue
            fby = {i: x for i, x in f.groupby("identity")}
            vby = {i: x for i, x in v.groupby("identity")}
            for track in ("no_gender", "gender"):
                for li in range(LISTS):
                    L = rng.choice(ids, k_, replace=False)
                    sex = {i: g.get(i) for i in L}
                    if track == "gender" and min(sum(s == x for s in sex.values()) for x in ("m", "f")) == 1:
                        L = rng.choice(ids, k_, replace=False)  # one retry; a lone sex gets no negatives below
                        sex = {i: g.get(i) for i in L}
                    # voices: UV * pairs distinct clips, reused up to the pair count
                    pool = pd.concat([vby[i] for i in L])
                    nv = min(len(pool), int(UV * 2 * NPOS))
                    vs = pool.iloc[rng.choice(len(pool), nv, replace=False)]
                    vs = vs.iloc[np.concatenate([np.arange(nv), rng.choice(nv, 2 * NPOS - nv, replace=True)])] if nv < 2 * NPOS else vs
                    vs = vs.iloc[rng.permutation(len(vs))]
                    used = set()
                    for k, (_, vrow) in enumerate(vs.iterrows()):
                        me, pos = vrow.identity, k < NPOS
                        if pos:
                            cand = fby[me]
                            same = cand[cand.video == vrow.video] if (samevid and d != "flag") else cand.iloc[:0]
                            cand = same if len(same) else cand
                        else:
                            others = [i for i in L if i != me and (track == "no_gender" or sex[i] == sex[me])]
                            if not others:
                                continue
                            cand = fby[rng.choice(others)]
                        free = cand[~cand.sha1.isin(used)]
                        frow = (free if len(free) else cand).iloc[rng.integers(len(free) if len(free) else len(cand))]
                        used.add(frow.sha1)
                        rows.append((f"{name}_{d}_{cond}_l{li:02d}/{track}", frow.source, frow.sha1, vrow.source, vrow.sha1, int(pos)))
            print(d, cond, len(ids), "ids", flush=True)
    t = pd.DataFrame(rows, columns=["cell", "face_source", "face_sha1", "voice_source", "voice_sha1", "label"])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / f"{name}.parquet")
    c = t.assign(grp=t.cell.str.replace(r"_l\d+/", "/", regex=True)).groupby("grp")
    print(c.agg(pairs=("label", "size"), pos=("label", "mean"), uv=("voice_sha1", "nunique"), uf=("face_sha1", "nunique")).to_string())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])))
