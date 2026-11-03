"""tailor_v10 step 3 scoring: p027's members with flip-averaged face inputs (no retraining).

For every face encoder block of a member: block = L2(L2(original) + L2(flipped)), then the usual 1/sqrt(k) scaling
(tv1.data.features); attribute blocks unchanged. arcface_r100 is flip-averaged in its cache already (flipped =
original). Applied to dev faces and to the CV faces of the flag and MAV cells (every cv_overall cell); Vox cells keep
the original inputs and are not reported. The Scorer (training-only statistics) is the member's own, so cue terms
are unchanged. Writes one run dir per member, `<member>_flip`, with cv_sim.npy and dev_sim.parquet (tv2.family input).

TV_ROOT=tailor_v7/x8 python tailor_v10/flip_score.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from errors import P027  # noqa: E402
from flip_extract import OUT as FLIP  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv1 import score as S  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv1.train import project  # noqa: E402
from tv2.family import run_dir  # noqa: E402
from tv2.run import ROOT  # noqa: E402
from tv2.system import load_model, snapshot  # noqa: E402

SELF_FLIPPED = {"arcface_r100"}


def flip_gather(source: str, enc: str, sha1: np.ndarray) -> np.ndarray:
    idx = pd.read_parquet(FLIP / source / enc / "index.parquet")
    rows = pd.Series(idx.emb_row.to_numpy(), index=idx.sha1.to_numpy()).reindex(sha1).to_numpy()
    assert not np.isnan(rows.astype(float)).any(), f"{source}/{enc}: flipped embedding missing"
    x = np.load(FLIP / source / enc / "emb.npy")[rows.astype(np.int64)].astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def tta_features(source: str, encoders: list[str], sha1: np.ndarray) -> np.ndarray:
    emb = [e for e in encoders if e not in D.ATTR]
    parts = []
    for e in emb:
        a = D.gather(source, e, sha1)
        if e not in SELF_FLIPPED:
            a = a + flip_gather(source, e, sha1)
            a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
        parts.append(a / np.sqrt(len(emb)))
    parts += [D.gather_attr(source, e, sha1) for e in encoders if e in D.ATTR]
    return np.concatenate(parts, axis=1)


def score_member(name: str, trials, held, pairs, fr, tta_rows, suffix: str = "_flip") -> None:
    src = run_dir(name)
    cfg = yaml.safe_load((src / "config.yaml").read_text())
    mdir = (D.REPO / cfg["rescored_from"]) if cfg.get("rescored_from") else src
    fe, ve = list(cfg["face"]), tuple(cfg["voice"])
    fbank, vbank = D.bank("face", tuple(fe)), D.bank("voice", ve)
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    xf = np.asarray(fbank.x[fi], np.float32)
    sub = fr.iloc[fi]
    hit = np.isin(fi, tta_rows)
    for s in sub.source[hit].unique():
        m = hit & (sub.source == s).to_numpy()
        xf[m] = tta_features(s, fe, sub.sha1.to_numpy()[m])
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dfx = tta_features("challenge", fe, fu)
    dvx = D.dev_features("voice", ve, vu)
    cv_all, dev_all = [], []
    for ck in sorted((mdir / "models").glob("seed*.pt")):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model = load_model(c)
        ff = np.zeros((len(fbank.x), model.face.out_dim), np.float32)
        vv = np.zeros((len(vbank.x), model.voice.out_dim), np.float32)
        ff[fi] = project(model.face, xf)
        vv[vi] = project(model.voice, vbank.x[vi])
        sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(c["id_index"]), held)
        cv_all.append(np.asarray(sc.cv(ff[trials.face], vv[trials.voice], trials), np.float64))
        dev = sc.dev(pairs, pd.Index(fu), project(model.face, dfx), pd.Index(vu), project(model.voice, dvx))
        dev_all.append(dev.to_numpy(np.float64))
    assert cv_all, f"{name}: no models in {mdir}"
    cv_sim, dev_sim = np.mean(cv_all, 0), np.mean(dev_all, 0)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}{suffix}"
    out.mkdir(parents=True)
    np.save(out / "cv_sim.npy", cv_sim.astype(np.float32))
    np.savez(out / "seed_sims.npz", cv=np.asarray(cv_all, np.float32), dev=np.asarray(dev_all, np.float32))  # 2026-11-03
    pairs.assign(sim=dev_sim)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "name": f"{name}{suffix}", "flip_tta": True,
                                                     "models_from": str(mdir.relative_to(D.REPO))}, sort_keys=False))
    res = {"cv": cv_from_scores(cv_sim, trials), "seeds": len(cv_all)}
    orig = np.load(src / "cv_sim.npy").astype(np.float64)
    res["cv_orig"] = cv_from_scores(orig, trials)
    (out / "result.json").write_text(json.dumps(res, indent=1))
    print(f"{name}: cv {res['cv_orig']['cv_overall']:.2f} -> {res['cv']['cv_overall']:.2f}", flush=True)


def main() -> None:
    """Default: p027 members, suffix _flip (step 3). Step 8 (2026-11-03): `flip_score.py --p029` = the p029 pool
    (4 kinds x {e_s2, g_peg, g_pemg} x {seeds 0-2, 3-5}), suffix _flipb, skipping members already rescored."""
    suffix, base = "_flip", P027
    if "--p029" in sys.argv:
        import seeds as SD

        suffix = "_flipb"
        base = [f"{k}_{t}" for v in SD.VARIANTS.values() for t in v for k in SD.KINDS]
    names = base + [f"{n}_full" for n in base]
    from tv2.family import member_snapshot

    with snapshot(member_snapshot(names)):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        pairs = D.dev_pairs()
        fr = D.rows_table("face")
        m = np.array([c.split("_")[0] in ("flag", "mav") for c in trials.cell])
        tta_rows = np.unique(trials.face[m])
        for n in names:
            if suffix != "_flip" and sorted((ROOT / "runs").glob(f"*_{n}{suffix}/result.json")):
                print(f"{n}: done already", flush=True)
                continue
            score_member(n, trials, held, pairs, fr, tta_rows, suffix)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
