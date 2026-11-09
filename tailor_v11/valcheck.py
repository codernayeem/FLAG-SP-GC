"""tailor_v12 step 5 (2026-11-09, USER "Do a" = option 1): a local validation that tracks dev better than the holdout CV.

Why: the holdout CV (validation v3, tv1.split) ranks p032's 255 config subsets with Spearman 0.56 against the dev
estimator of the same holdout-run models and 0.30 against the full-run reading (pruning phase 1); its 3-seed seed noise
is ~0.3 (step 4). Its English cells rest on 14 held-out FLAG ids (844 voices) and its unheard cells on MAV-Celeb
(Urdu / German), while 133 held-out South Asian ids with non-English voices (VoxCeleb2 dev 30, VoxBlink2 103) are
unused. Same held-out ids (holdout_ids(0)), so every existing holdout-run model can be re-scored without retraining.

Cells (all held-out, non-augmented rows; negatives = a random face of another identity of the SAME cell, same gender
on the gender track; every voice of the cell is a positive once (cap 6,000 voices, sampled) with K = 4 negatives;
trial seed fixed; built once, `runs/valcheck_trials.npz`):
  flag     FLAG train ids, English              mav_en   MAV-Celeb ids, English        vox_en  VoxCeleb2 dev ids, English
  mav_un   MAV-Celeb ids, non-English           sa_un    South Asian ids (vox2dev SA list + VoxBlink2 SA list), non-English
  vox_un   other VoxCeleb2 dev / VoxBlink2 ids, non-English
Designs (each = mean over the two tracks of the stated mean of cell EERs), fixed before any result:
  V0  the current holdout CV (cv_overall from the runs' own cv_sim.npy)
  V1  mean(flag, mav_un)                         (V0's composition, bigger trial lists)
  V2  mean(mean(flag, mav_en, vox_en), sa_un)    (dev-like: English half, South Asian unheard half)
  V3  mean of all 6 cells
  V4  mean(flag, sa_un)
  diagnostics: sa_un alone, mean(flag, mav_en, vox_en) alone
Pool (banks still on disk): p032's 8 configs, base runs (no flip; same models as the `_flipb` twins), seed sets
s012 / s345 / s678 (fresh, step 4); for the confirmation, the 6 MLP-kind configs (step 2) as well.
Targets: new dev estimator (ground_truth_v0/new, NOT CodaBench) of the same family on the holdout runs ("hold", same
models) and on the full runs ("full", what systems are judged on).
  A  selection   255 config subsets x s012: Spearman of each design with hold and with full
  B  confirm     the same on s345 and on s678 (independent heads); seed-half agreement of each design
                 (Spearman s012 ~ s345 over the 255 subsets) and its family-level seed noise (|s012 - s345|)
  C  confirm     p032's 8 + the 6 MLP-kind configs: the 63 non-empty subsets of the MLP configs added to p032, s012/s345
Adoption rule: the design with the highest mean Spearman (hold, full) on A among V1-V4 is adopted as "CV v4" (reported
next to the old CV from now on) only if it beats V0 on both targets in B (s345 and s678) and in C. Nothing is selected
for CodaBench here.

  build | score NAME... | eval
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/valcheck.py CMD
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import seeds as SD  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from flag.metrics import eer  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import member_snapshot, run_dir  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
TRIALS = OUT / "valcheck_trials.npz"
SIMS = OUT / "valcheck"
CELLS = ["flag", "mav_en", "vox_en", "mav_un", "sa_un", "vox_un"]
K_NEG, CAP = 4, 6000
SETS = {"s012": ("g_peg_g09", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345"), "s678": ("g_peg_s678", "g_pemg_s678")}
NEW_SETS = {"s012": ("g_peg_s0", "g_pemg"), "s345": ("g_peg_s345", "g_pemg_s345")}
MLP = ["p2r1_mlpr100_l12", "p2r1_mlpfc7r_l12", "p2r1_mlpfarl_l12"]


def pool() -> list[str]:
    p = [f"{k}_{t}" for ts in SETS.values() for t in ts for k in SD.KINDS]
    return p + [f"{k}_{t}" for ts in NEW_SETS.values() for t in ts for k in MLP]


def cell_of(rows: pd.DataFrame, sa: set[str]) -> np.ndarray:
    src = rows.source.to_numpy()
    eng = rows.english.to_numpy()
    is_sa = rows.identity.isin(sa).to_numpy()
    flag = np.isin(src, ["challenge"])
    mav = np.char.startswith(src.astype(str), "mav")
    vox2 = np.char.startswith(src.astype(str), "vox2dev")
    vb2 = src == "voxblink2"
    c = np.full(len(rows), "", object)
    c[flag & eng] = "flag"
    c[mav & eng] = "mav_en"
    c[vox2 & eng] = "vox_en"
    c[mav & ~eng] = "mav_un"
    c[(vox2 | vb2) & ~eng & is_sa] = "sa_un"
    c[(vox2 | vb2) & ~eng & ~is_sa] = "vox_un"
    return c


def build() -> None:
    with snapshot(member_snapshot(pool()[:1])):
        held = SP.holdout_ids(0)
        g = D.identity_gender()
        fr = D.rows_table("face").reset_index(drop=True)
        vr = D.rows_table("voice").reset_index(drop=True)
    sa = set(open(D.REPO / "tailor_data/work/idsets/vox2dev_southasia.txt").read().split())
    sa |= set(open(D.REPO / "tailor_data/work/idsets/vb2_southasia_s2.txt").read().split())
    fr = fr[fr.identity.isin(held) & ~fr.aug]
    vr = vr[vr.identity.isin(held) & ~vr.aug]
    vr = vr.assign(cell=cell_of(vr, sa))
    face_by_id = {i: v.to_numpy() for i, v in fr.groupby("identity").groups.items()}
    rng = np.random.default_rng(20261109)
    cells, faces, voices, labels = [], [], [], []
    for c in CELLS:
        v = vr[(vr.cell == c) & vr.identity.isin(face_by_id.keys())]
        ids = np.array(sorted(v.identity.unique()))
        sex = g.reindex(ids).to_numpy()
        vi = v.index.to_numpy()
        if len(vi) > CAP:
            vi = np.sort(rng.choice(vi, CAP, replace=False))
        vid = vr.identity
        for track in D.TRACKS:
            pf = [rng.choice(face_by_id[vid[r]]) for r in vi]
            nf, nv = [], []
            for r in vi:
                me = vid[r]
                ok = ids != me
                if track == "gender":
                    ok &= sex == g.get(me)
                for o in rng.choice(ids[ok], K_NEG):
                    nf.append(rng.choice(face_by_id[o]))
                    nv.append(r)
            cells += [f"{c}/{track}"] * (len(vi) + len(nv))
            faces += pf + nf
            voices += list(vi) + nv
            labels += [1] * len(vi) + [0] * len(nv)
        print(f"{c}: {len(ids)} ids, {len(vi)} voices", flush=True)
    np.savez(TRIALS, cell=np.array(cells), face=np.array(faces, np.int64), voice=np.array(voices, np.int64),
             label=np.array(labels, np.int8))
    print(f"{len(labels)} trials -> {TRIALS}", flush=True)


def trials() -> SP.Trials:
    z = np.load(TRIALS)
    return SP.Trials(z["cell"], z["face"], z["voice"], z["label"])


def score() -> None:
    from tv1 import score as S
    from tv1.train import project
    from tv2.system import load_model

    SIMS.mkdir(exist_ok=True)
    t = trials()
    names = sys.argv[2:] or pool()
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        for n in names:
            out = SIMS / f"{n}.npy"
            if out.exists():
                continue
            src = run_dir(n)
            cfg = yaml.safe_load((src / "config.yaml").read_text())
            mdir = (D.REPO / cfg["rescored_from"]) if cfg.get("rescored_from") else src
            fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
            fi, vi = np.unique(t.face), np.unique(t.voice)
            xf, xv = np.asarray(fbank.x[fi], np.float32), np.asarray(vbank.x[vi], np.float32)
            per = []
            for ck in sorted((mdir / "models").glob("seed*.pt")):
                c = torch.load(ck, map_location="cpu", weights_only=False)
                model = load_model(c)
                ff = np.zeros((len(fbank.x), model.face.out_dim), np.float32)
                vv = np.zeros((len(vbank.x), model.voice.out_dim), np.float32)
                ff[fi] = project(model.face, xf)
                vv[vi] = project(model.voice, xv)
                sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(c["id_index"]), held)
                per.append(np.asarray(sc.cv(ff[t.face], vv[t.voice], t), np.float32))
            assert len(per) == 3, (n, len(per))
            np.save(out, np.mean(per, 0))
            print(f"scored {n}", flush=True)


def design_values(s: np.ndarray, t: SP.Trials, cellmask: dict) -> dict[str, float]:
    e = {}
    for c in CELLS:
        e[c] = np.mean([100 * eer(t.label[cellmask[(c, k)]], s[cellmask[(c, k)]]) for k in D.TRACKS])
    en = np.mean([e["flag"], e["mav_en"], e["vox_en"]])
    return {"V1": np.mean([e["flag"], e["mav_un"]]), "V2": np.mean([en, e["sa_un"]]), "V3": np.mean([e[c] for c in CELLS]),
            "V4": np.mean([e["flag"], e["sa_un"]]), "d_sa_un": e["sa_un"], "d_en": en, **{f"cell_{c}": e[c] for c in CELLS}}


def evaluate() -> None:
    import cues as C

    t = trials()
    cellmask = {(c, k): t.cell == f"{c}/{k}" for c in CELLS for k in D.TRACKS}
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    pairs = D.dev_pairs()
    with snapshot(member_snapshot(pool()[:1])):
        old = SP.build_trials(SP.holdout_ids(0), 0)
    cache: dict = {}

    def member(n: str):
        if n not in cache:
            d, f = run_dir(n), run_dir(f"{n}_full")
            cache[n] = (np.load(SIMS / f"{n}.npy").astype(np.float64), np.load(d / "cv_sim.npy").astype(np.float64),
                        pd.read_parquet(d / "dev_sim.parquet").sim.to_numpy(np.float64),
                        pd.read_parquet(f / "dev_sim.parquet").sim.to_numpy(np.float64))
        return cache[n]

    def family(names: list[str]) -> dict:
        m = [member(n) for n in names]
        new, cv, dh, df = (np.mean([x[i] for x in m], 0) for i in range(4))
        return {"V0": cv_from_scores(cv, old)["cv_overall"], **design_values(new, t, cellmask),
                "hold": C.new_eer(dh, pairs, lab)["overall"], "full": C.new_eer(df, pairs, lab)["overall"]}

    configs = [(k, v) for v in ("g_peg", "g_pemg") for k in SD.KINDS]
    tag = {s: {"g_peg": ts[0], "g_pemg": ts[1]} for s, ts in SETS.items()}
    rows = []
    for sset in SETS:
        for r in range(1, 9):
            for sub in itertools.combinations(range(8), r):
                names = [f"{configs[i][0]}_{tag[sset][configs[i][1]]}" for i in sub]
                rows.append({"set": "A" if sset == "s012" else "B", "seeds": sset, "subset": "+".join(map(str, sub)),
                             "n_cfg": r, **family(names)})
        print(f"{sset}: 255 subsets done", flush=True)
    base = {s: [f"{k}_{t}" for t in SETS[s] for k in SD.KINDS] for s in ("s012", "s345")}
    for sset in ("s012", "s345"):
        mlp = [(k, t) for t in NEW_SETS[sset] for k in MLP]
        for r in range(1, 7):
            for sub in itertools.combinations(range(6), r):
                names = base[sset] + [f"{mlp[i][0]}_{mlp[i][1]}" for i in sub]
                rows.append({"set": "C", "seeds": sset, "subset": "p032+" + "+".join(map(str, sub)), "n_cfg": 8 + r,
                             **family(names)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "valcheck_families.csv", index=False)
    designs = ["V0", "V1", "V2", "V3", "V4", "d_sa_un", "d_en"]
    rep = []
    for (sset, seeds), g in df.groupby(["set", "seeds"]):
        for dsg in designs:
            rep.append({"set": sset, "seeds": seeds, "design": dsg, "n": len(g),
                        "rho_hold": spearmanr(g[dsg], g.hold)[0], "rho_full": spearmanr(g[dsg], g.full)[0]})
    rep = pd.DataFrame(rep)
    rep["rho_mean"] = (rep.rho_hold + rep.rho_full) / 2
    a = df[df.seeds == "s012"].set_index("subset")
    b = df[(df.seeds == "s345") & (df.set == "B")].set_index("subset")
    a = a.loc[b.index]
    halves = pd.DataFrame([{"design": d, "halves_rho": spearmanr(a[d], b[d])[0],
                            "noise_all8": abs(a.loc["0+1+2+3+4+5+6+7", d] - b.loc["0+1+2+3+4+5+6+7", d]),
                            "spread_sd": a[d].std()} for d in designs + ["hold", "full"]])
    rep.to_csv(OUT / "valcheck_spearman.csv", index=False)
    halves.to_csv(OUT / "valcheck_halves.csv", index=False)
    pd.set_option("display.width", 250)
    print(rep.pivot_table(index="design", columns=["set", "seeds"], values=["rho_hold", "rho_full"]).round(3).to_string())
    print(halves.round(3).to_string(index=False))
    A = rep[(rep.set == "A") & rep.design.isin(["V1", "V2", "V3", "V4"])].sort_values("rho_mean", ascending=False)
    best = A.design.iloc[0]
    print(f"A winner: {best} (rho_mean {A.rho_mean.iloc[0]:.3f})", flush=True)
    ok = True
    for sset, seeds in (("B", "s345"), ("B", "s678"), ("C", "s012"), ("C", "s345")):
        r = rep[(rep.set == sset) & (rep.seeds == seeds)].set_index("design")
        beat = (r.loc[best, "rho_hold"] > r.loc["V0", "rho_hold"]) and (r.loc[best, "rho_full"] > r.loc["V0", "rho_full"])
        print(f"  {sset}/{seeds}: {best} hold {r.loc[best, 'rho_hold']:.3f} vs V0 {r.loc['V0', 'rho_hold']:.3f}, "
              f"full {r.loc[best, 'rho_full']:.3f} vs V0 {r.loc['V0', 'rho_full']:.3f} -> {'beats' if beat else 'does not beat'}")
        ok &= beat
    print(f"ADOPT {best} as CV v4" if ok else f"NOT ADOPTED ({best} fails a confirmation)", flush=True)


if __name__ == "__main__":
    {"build": build, "score": score, "eval": evaluate}[sys.argv[1]]()
