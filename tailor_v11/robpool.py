"""tailor_v12 step 7 (2026-11-09, USER "Go"): robust voice pooling at scoring time (the voice counterpart of the face flip).

Voice clip embeddings of the window encoders (wespeaker_r293, ecapa_sb, wespeaker_r34, vb2_samr100ft) are
L2(mean of L2 window embeddings), 3 s windows / 1.5 s hop for clips > 6 s. Dev clips run to 82 s with music and other
voices. Rule, fixed before any result, applied to ONE clip from ITS OWN windows only (no statistic from other clips or
lists; same rule for every clip, train-free, so no test-set adaptation; the face flip is the same kind of per-input
transform):
  clip with n >= 4 windows: drop the floor(n * q) windows with the lowest cosine to the clip's own mean, re-mean, L2.
  q = 0.25 PRIMARY; q = 0.5 diagnostic. Clips with < 4 windows unchanged. aud24_l12 (no windows) unchanged.
Applied to the voices of the scored pairs (dev pairs, CV trials); training rows, trained heads and the age / gender
cues unchanged. Face flip kept as in p032. Members = p032's 16 runs, hold + full -> `<name>_rp25` / `_rp50` run dirs.
Bar vs p032 (CV 15.21 / full 15.91): full gain >= 0.2 with CV not worse by > 0.1 = replacement, 0.1-0.2 = upload
candidate; holdout reading must not contradict; both seed halves must point the same way.
Estimator = ground_truth_v0/new, NOT CodaBench.
  score Q | eval
TV_ROOT=tailor_v7/x8 PYTHONPATH=tailor_v10:tailor_v9:tailor_v1:tailor_v2:tailor_v0:src python tailor_v11/robpool.py CMD
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v10"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import seeds as SD  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2.family import member_snapshot, run_dir  # noqa: E402
from tv2.system import snapshot  # noqa: E402

OUT = D.REPO / "tailor_v11" / "runs"
WIN = ("wespeaker_r293", "ecapa_sb", "wespeaker_r34", "vb2_samr100ft")
MIN_WIN = 4
CELLS = ["no_gender/English", "no_gender/Bangla", "gender/English", "gender/Bangla"]
MEM = [f"{k}_{t}" for t in ("g_peg_g09", "g_peg_s345", "g_pemg", "g_pemg_s345") for k in SD.KINDS]


@lru_cache(maxsize=None)
def windows(source: str, enc: str) -> tuple[dict, np.ndarray]:
    w = pd.read_parquet(D.FEAT / source / enc / "windows.parquet", columns=["sha1"])
    x = np.load(D.FEAT / source / enc / "windows.npy", mmap_mode="r")
    pos = {s: np.asarray(ix) for s, ix in w.groupby("sha1").indices.items()}
    return pos, x


def pooled(source: str, enc: str, sha1: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """(mask of clips changed, their new L2 embeddings) for the given sha1s, from each clip's own windows."""
    pos, x = windows(source, enc)
    changed = np.zeros(len(sha1), bool)
    out = np.zeros((len(sha1), x.shape[1]), np.float32)
    for i, s in enumerate(sha1):
        ix = pos.get(s)
        if ix is None or len(ix) < MIN_WIN:
            continue
        w = np.asarray(x[np.sort(ix)], np.float32)
        w /= np.linalg.norm(w, axis=1, keepdims=True).clip(1e-8)
        m = w.mean(0)
        m /= np.linalg.norm(m)
        keep = np.argsort(-(w @ m))[: len(w) - int(np.floor(len(w) * q))]
        e = w[keep].mean(0)
        out[i] = e / np.linalg.norm(e)
        changed[i] = True
    return changed, out


def voice_features(source: str, encoders: list[str], sha1: np.ndarray, base: np.ndarray, q: float) -> np.ndarray:
    """Replace the window-encoder blocks of `base` (= D.features layout: L2 blocks / sqrt(k), attributes after)."""
    x = np.array(base, np.float32, copy=True)
    emb = [e for e in encoders if e not in D.ATTR]
    k, col = len(emb), 0
    for e in emb:
        dim = D.cache_emb(source, e).shape[1]
        if e in WIN:
            ch, new = pooled(source, e, sha1, q)
            x[ch, col : col + dim] = new[ch] / np.sqrt(k)
        col += dim
    return x


def score_member(name: str, q: float, trials, held, pairs, fr, vr, tta_rows) -> None:
    from flip_score import load_model, tta_features  # noqa: F401

    from tv1 import score as S
    from tv1.train import project
    from tv2.run import ROOT

    suffix = f"_rp{int(q * 100)}"
    if sorted((ROOT / "runs").glob(f"*_{name}{suffix}/result.json")):
        print(f"{name}{suffix}: done already", flush=True)
        return
    src = run_dir(name)
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    mdir = (D.REPO / cfg["rescored_from"]) if cfg.get("rescored_from") else src
    fe, ve = list(cfg["face"]), list(cfg["voice"])
    fbank, vbank = D.bank("face", tuple(fe)), D.bank("voice", tuple(ve))
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    xf = np.asarray(fbank.x[fi], np.float32)
    sub = fr.iloc[fi]
    hit = np.isin(fi, tta_rows)
    for s in sub.source[hit].unique():
        m = hit & (sub.source == s).to_numpy()
        xf[m] = tta_features(s, fe, sub.sha1.to_numpy()[m])
    xv = np.asarray(vbank.x[vi], np.float32)
    vs = vr.iloc[vi]
    for s in vs.source.unique():
        m = (vs.source == s).to_numpy()
        xv[m] = voice_features(s, ve, vs.sha1.to_numpy()[m], xv[m], q)
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dfx = tta_features("challenge", fe, fu)
    dvx = voice_features("challenge", ve, vu, D.dev_features("voice", tuple(ve), vu), q)
    cv_all, dev_all = [], []
    for ck in sorted((mdir / "models").glob("seed*.pt")):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model = load_model(c)
        ff = np.zeros((len(fbank.x), model.face.out_dim), np.float32)
        vv = np.zeros((len(vbank.x), model.voice.out_dim), np.float32)
        ff[fi] = project(model.face, xf)
        vv[vi] = project(model.voice, xv)
        sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(c["id_index"]), held)
        cv_all.append(np.asarray(sc.cv(ff[trials.face], vv[trials.voice], trials), np.float64))
        dev = sc.dev(pairs, pd.Index(fu), project(model.face, dfx), pd.Index(vu), project(model.voice, dvx))
        dev_all.append(dev.to_numpy(np.float64))
    assert len(cv_all) == 3, name
    cv_sim, dev_sim = np.mean(cv_all, 0), np.mean(dev_all, 0)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}{suffix}"
    out.mkdir(parents=True)
    np.save(out / "cv_sim.npy", cv_sim.astype(np.float32))
    pairs.assign(sim=dev_sim)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "name": f"{name}{suffix}", "flip_tta": True,
                                                     "voice_robust_pool": {"q": q, "min_windows": MIN_WIN},
                                                     "models_from": str(mdir.relative_to(D.REPO))}, sort_keys=False))
    (out / "result.json").write_text(json.dumps({"cv": cv_from_scores(cv_sim, trials), "seeds": 3}, indent=1))
    print(f"{name}{suffix}: cv {cv_from_scores(cv_sim, trials)['cv_overall']:.3f}", flush=True)


def score() -> None:
    q = float(sys.argv[2])
    names = MEM + [f"{n}_full" for n in MEM]
    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        fr, vr = D.rows_table("face"), D.rows_table("voice")
        m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
        tta_rows = np.unique(trials.face[m])
        vu = pairs.voice_sha1.unique()
        n_ch = pooled("challenge", "wespeaker_r293", vu, q)[0].sum()
        print(f"q {q}: {n_ch} of {len(vu)} dev voices have >= {MIN_WIN} windows and change", flush=True)
        for n in names:
            score_member(n, q, trials, held, pairs, fr, vr, tta_rows)
    print("DONE", flush=True)


def evaluate() -> None:
    import ages as AG
    import cues as C
    from track import BASE

    from tv1 import estimate as E
    from tv2.family import mean_of

    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    with snapshot(member_snapshot([f"{n}_flipb" for n in MEM])):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        cues = C.cue_terms(held, trials, pairs)
        ag = AG.ages(held, trials, pairs)
    ng = (np.array([c.split("/")[1] == "no_gender" for c in trials.cell]), pairs.track.to_numpy() == "no_gender")
    idx = (0, 1, 1)
    gen = (cues["gen_cv"], cues["gen_dev"], cues["gen_dev"])
    age = (cues["age_age_cv"], cues["age_age_dev"], cues["age_age_dev"])
    ngs = (ng[0], ng[1], ng[1])
    wv = [1.0 / (1.0 + (np.nan_to_num(np.nanstd(np.stack([ag[k][i] for k in ("aud", "aud24", "ridge")]), 0)) / 8.0) ** 2)
          for i in idx]
    rows = []

    def report(what, members, suffix, group, zname=None):
        cv, dh = mean_of([f"{n}{suffix}" for n in members], None)
        _, df = mean_of([f"{n}_full{suffix}" for n in members], None)
        s = []
        for i, x in enumerate((cv, dh, df)):
            raw = x - C.add(0, gen[i], age[i], ngs[i], BASE)
            s.append(C.add(raw, gen[i], age[i] * wv[i], ngs[i], BASE))
        f = C.new_eer(s[2], pairs, lab)
        r = {"group": group, "what": what, "cv": cv_from_scores(s[0], trials)["cv_overall"],
             "hold": C.new_eer(s[1], pairs, lab)["overall"], "full": f["overall"], **{c: f[c] for c in CELLS}}
        if zname:
            z = E.write_dev_zip(pd.Series(s[2], index=pairs.index), pairs, OUT / zname)
            o = subprocess.run([sys.executable, "ground_truth_v0/new/evaluate_submission.py", str(z)], cwd=D.REPO,
                               capture_output=True, text=True).stdout
            r["zip_estimator"] = [ln for ln in o.splitlines() if "OVERALL" in ln.upper()][-1].strip()
        rows.append(r)
        print(r, flush=True)

    report("REF p032 (logged 15.21 / 15.91)", MEM, "_flipb", "6 seeds", "rp_p032_check.zip")
    report("PRIMARY robust pool q 0.25", MEM, "_rp25", "6 seeds", "rp25_full.zip")
    if all(sorted((D.REPO / "tailor_v7/x8/runs").glob(f"*_{n}{s}_rp50/result.json")) for n in MEM for s in ("", "_full")):
        report("diag robust pool q 0.5", MEM, "_rp50", "6 seeds")
    for h, keep in (("s012", lambda n: "s345" not in n), ("s345", lambda n: "s345" in n)):
        ms = [n for n in MEM if keep(n)]
        report("p032 half", ms, "_flipb", h)
        report("PRIMARY half", ms, "_rp25", h)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "robpool.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.drop(columns=["zip_estimator"], errors="ignore").round(3).to_string(index=False))


if __name__ == "__main__":
    {"score": score, "eval": evaluate}[sys.argv[1]]()
