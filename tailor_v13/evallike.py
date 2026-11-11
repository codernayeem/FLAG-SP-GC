"""tailor_v13 EVAL-LIKE benchmark (2026-11-11): labelled validation lists shaped like the eval set, from identities each
model never saw. No eval data, no dev data.

Why: the eval set has ~10 identities per list set (6 m / 4 f), gender lists draw negatives from 3-5 same-gender people;
dev (30 ids) and the holdout CV (14 ids, 25 trials per cell scale) never test that regime, and dev selection overfit.

Lists per FLAG fold k in 1..4 (fold runs `<member>_k<k>` of tailor_v12 step 4; fold 0 lost its checkpoints):
- heard: the 14 FLAG ids held out of fold k (English), unheard: the MAV-Celeb held ids with non-English speech (held
  in every fold run). Each draw picks 10 ids (6 m / 4 f), log-normal identity weights, 450 pairs per list, 50%
  positives, 80% unique voices (reuse), faces without replacement; gender lists: same-gender negatives.
- 8 draws x 2 domains x 2 tracks per fold, fixed seeds (the same lists for every candidate).
Scores: per (member run, seed) the model part (tower cosine after degender on gender lists) is cached; cues are added
once per fold (gender agreement 0.09 on no_gender, age agreement 0.06 x voice-age confidence s0 8 = p032 scoring),
member mean as the frozen systems. No face flip (same for all candidates).

TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src nice .venv/bin/python tailor_v13/evallike.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
import seeds as SD  # noqa: E402
from flag.metrics import eer  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import score as S  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.attrs import age_agreement, age_calibration, age_confidence, fit_voice_age  # noqa: E402
from tv1.train import project  # noqa: E402
from tv2.family import run_dir  # noqa: E402
from tv2.system import load_model, snapshot  # noqa: E402

OUT = D.REPO / "tailor_v13" / "runs"
CACHE = D.REPO / "tailor_data" / "work" / "evallike"
SNAP = {"voxblink2": {"voice": 32326, "face": 32569}}
FOLDS = (1, 2, 3, 4)
N_DRAWS, N_PAIRS, N_M, N_F = 8, 450, 6, 4
MK = ["p2r1_mlpr100_l12", "p2r1_mlpfc7r_l12", "p2r1_mlpfarl_l12"]
P032 = [f"{k}_{t}" for t in ("g_peg_g09", "g_pemg") for k in SD.KINDS]
CANDS = {
    "p032": P032,
    "nor34": [f"{k}_{t}_nor34" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS],
    "mlpk": P032 + [f"{k}_{t}" for t in ("g_peg_s0", "g_pemg") for k in MK],
    "emo6": [f"{k}_{t}_emo6" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS],
    "al618": [f"{k}_{t}_al618" for t in ("g_peg_s0", "g_pemg") for k in SD.KINDS],
}
CELLS = ["flag_heard/no_gender", "mav_unheard/no_gender", "flag_heard/gender", "mav_unheard/gender"]


def make_lists(k: int) -> SP.Trials:
    """Eval-shaped labelled lists for fold k (cells '<domain>_<cond>/<track>'; draw index in a parallel array)."""
    rng = np.random.default_rng(7000 + k)
    held = SP.holdout_ids(0, k)
    g = D.identity_gender()
    fr = D.rows_table("face").reset_index(drop=True)
    vr = D.rows_table("voice").reset_index(drop=True)
    fr = fr[fr.identity.isin(held) & ~fr.aug].assign(domain=lambda x: x.source.map(SP._domain))
    vr = vr[vr.identity.isin(held) & ~vr.aug].assign(domain=lambda x: x.source.map(SP._domain))
    cells, faces, voices, labels, draws = [], [], [], [], []
    for dom, english, cond in (("flag", True, "heard"), ("mav", False, "unheard")):
        v = vr[(vr.domain == dom) & (vr.english == english)]
        f = fr[fr.domain == dom]
        ids = sorted(set(v.identity) & set(f.identity))
        male = [i for i in ids if g.get(i) == "m"]
        female = [i for i in ids if g.get(i) == "f"]
        vby = {i: x.index.to_numpy() for i, x in v.groupby("identity")}
        fby = {i: x.index.to_numpy() for i, x in f.groupby("identity")}
        for d in range(N_DRAWS):
            pick = list(rng.choice(male, min(N_M, len(male)), replace=False)) + \
                list(rng.choice(female, min(N_F, len(female)), replace=False))
            w = rng.lognormal(0, 0.5, len(pick))
            for track in ("no_gender", "gender"):
                n_u = int(0.8 * N_PAIRS)
                cnt = rng.multinomial(n_u, w / w.sum())
                pool = []
                for i, c in zip(pick, cnt):
                    rows = vby[i]
                    pool += list(rng.choice(rows, min(int(c), len(rows)), replace=False))
                pool = np.array(pool)
                slots = np.concatenate([pool, rng.choice(pool, N_PAIRS - len(pool))])
                rng.shuffle(slots)
                lab = np.r_[np.ones(N_PAIRS // 2, int), np.zeros(N_PAIRS - N_PAIRS // 2, int)]
                left = {i: list(rng.permutation(fby[i])) for i in pick}
                vid = vr.identity
                for r, y in zip(slots, lab):
                    me = vid[r]
                    if y:
                        fi = me
                    else:
                        cand = [i for i in pick if i != me and (track == "no_gender" or g.get(i) == g.get(me))]
                        fi = cand[rng.integers(len(cand))]
                    fr_row = left[fi].pop() if left[fi] else rng.choice(fby[fi])
                    cells.append(f"{dom}_{cond}/{track}")
                    faces.append(int(fr_row))
                    voices.append(int(r))
                    labels.append(int(y))
                    draws.append(d)
    t = SP.Trials(np.array(cells), np.array(faces, np.int64), np.array(voices, np.int64), np.array(labels, np.int8))
    t.draw = np.array(draws)
    return t


def lists_key(t: SP.Trials) -> str:
    h = hashlib.sha1(t.face.tobytes() + t.voice.tobytes() + t.label.tobytes() + "|".join(t.cell).encode())
    return h.hexdigest()[:10]


_BANKS: dict = {}


def bank(modality: str, enc: tuple):
    key = (modality, enc)
    if key not in _BANKS:
        _BANKS[key] = D.bank(modality, enc)
    return _BANKS[key]


def member_base(run: str, k: int, t: SP.Trials, key: str) -> np.ndarray:
    """Mean over seeds of the model part of the score (cosine after degender on its tracks) on the lists."""
    p = CACHE / f"k{k}_{key}" / f"{run}.npy"
    if p.exists():
        return np.load(p)
    rd = run_dir(f"{run}_k{k}")
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    assert cfg.get("split_fold") == k, (run, k, cfg.get("split_fold"))
    fb, vb = bank("face", tuple(cfg["face"])), bank("voice", tuple(cfg["voice"]))
    held = SP.holdout_ids(0, k)
    track = np.array([c.split("/")[1] for c in t.cell])
    fi, vi = np.unique(t.face), np.unique(t.voice)
    out = []
    for ck in sorted((rd / "models").glob("seed*.pt")):
        ckpt = torch.load(ck, map_location="cpu", weights_only=False)
        model = load_model(ckpt)
        sc = S.Scorer({"degender": cfg.get("score", {}).get("degender", [])}, model, fb, vb,
                      pd.Index(ckpt["id_index"]), held)
        ff = np.zeros((fi.max() + 1, model.face.out_dim), np.float32)
        vv = np.zeros((vi.max() + 1, model.voice.out_dim), np.float32)
        ff[fi] = project(model.face, fb.x[fi])
        vv[vi] = project(model.voice, vb.x[vi])
        out.append(sc.pairs(ff[t.face], vv[t.voice], track))
    assert len(out) == 3, (run, k, len(out))
    m = np.mean(out, 0)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, m)
    return m


def cues(k: int, t: SP.Trials) -> dict:
    held = SP.holdout_ids(0, k)
    fr, vr = D.rows_table("face").reset_index(drop=True), D.rows_table("voice").reset_index(drop=True)
    fs, fh = fr.source.to_numpy()[t.face], fr.sha1.to_numpy()[t.face]
    vs, vh = vr.source.to_numpy()[t.voice], vr.sha1.to_numpy()[t.voice]
    pf, pv = D.p_male("face", fs, fh), D.p_male("voice", vs, vh)
    calib = age_calibration(held, voice_age="age")
    calib24 = age_calibration(held, voice_age="age24")
    conf_model = S._ridge_cached(frozenset(held), len(vr), fit_voice_age)
    return {"same": pf * pv + (1 - pf) * (1 - pv), "age": age_agreement(fs, fh, vs, vh, calib, "age", None),
            "conf": age_confidence(vs, vh, calib, calib24, conf_model, 8.0)}


def list_eers(t: SP.Trials, s: np.ndarray) -> pd.DataFrame:
    rows = []
    for c in CELLS:
        for d in range(N_DRAWS):
            m = (t.cell == c) & (t.draw == d)
            rows.append({"cell": c, "draw": d, "eer": 100 * eer(t.label[m], s[m])})
    return pd.DataFrame(rows)


def score(base: np.ndarray, cu: dict, t: SP.Trials, wg: float = 0.09, wa: float = 0.06, conf: bool = True) -> np.ndarray:
    ng = np.array([c.endswith("/no_gender") for c in t.cell])
    a = cu["age"] * (cu["conf"] if conf else 1.0)
    return base + wg * cu["same"] * ng + wa * a


def main() -> None:
    names = sys.argv[1:] or list(CANDS)
    rows = []
    with snapshot(SNAP):
        for k in FOLDS:
            t = make_lists(k)
            key = lists_key(t)
            cu = cues(k, t)
            print(f"fold {k}: {len(t.cell)} trials, key {key}, ids per cell "
                  f"{pd.Series(t.cell).value_counts().to_dict()}", flush=True)
            for c in names:
                base = np.mean([member_base(r, k, t, key) for r in CANDS[c]], 0)
                np.save(CACHE / f"k{k}_{key}" / f"_cand_{c}.npy", base)
                e = list_eers(t, score(base, cu, t)).assign(cand=c, fold=k)
                rows.append(e)
                print(c, k, e.groupby("cell").eer.mean().round(2).to_dict(), "mean", round(e.eer.mean(), 3), flush=True)
    df = pd.concat(rows)
    df.to_csv(OUT / "evallike_lists.csv", index=False)
    piv = df.groupby(["cand", "cell"]).eer.mean().unstack()[CELLS]
    piv["overall"] = piv.mean(1)
    ref = df[df.cand == "p032"].set_index(["fold", "cell", "draw"]).eer
    for c in names:
        d = df[df.cand == c].set_index(["fold", "cell", "draw"]).eer - ref
        per = d.groupby(["fold", "draw"]).mean()  # one value per list set (4 cells)
        piv.loc[c, "d_vs_p032"] = per.mean()
        piv.loc[c, "se"] = per.std(ddof=1) / np.sqrt(len(per)) if c != "p032" else np.nan
    print(piv.round(3).to_string())
    piv.to_csv(OUT / "evallike.csv")


if __name__ == "__main__":
    main()
