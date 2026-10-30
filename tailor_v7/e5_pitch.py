"""E5 (tailor_v7): a pitch / vocal-tract cue next to the age cue (USER 2026-10-25: "Go").

    TV_ROOT=tailor_v6 python tailor_v7/e5_pitch.py measure      # Praat F0 + formants for the needed voices (CPU)
    TV_ROOT=tailor_v6 python tailor_v7/e5_pitch.py fit          # face -> voice-pitch regressors, held-out accuracy
    TV_ROOT=tailor_v6 python tailor_v7/e5_pitch.py cue          # cue on p024: CV grid, one estimator call per variant

Per voice clip (whole clip, no VAD; fixed Praat settings, the same for every clip of every list):
  f0     median F0 in semitones re 100 Hz over voiced frames (to_pitch_ac, floor 60 Hz, ceiling 400 Hz)
  f0sd   standard deviation of F0 (semitones) over voiced frames
  vtl    apparent vocal-tract length (cm) from the formant spacing of median F1-F4 (Burg, 5 formants up to 5250 Hz):
         Fi = (2i - 1) dF / 2, dF by least squares, vtl = c / (2 dF), c = 35000 cm/s
Face side: ridge from face embeddings to the identity's mean voice f0 / vtl, fitted on TRAINING identities only
(held-out ids of the p024 CV split excluded). Cue per pair: -|predicted(face) - measured(voice)| / scale (scale = the
training residual sd), added as w * cue on every list (no language, no list statistics). w is chosen on local CV;
the estimator scores each variant once. Rule (written before the run, as E1): a variant goes on only if its estimator
overall is >= 0.35 better than p024 and its CV is not worse by more than 0.10.
"""

from __future__ import annotations

import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["tailor_v0", "tailor_v6"]

from tv1 import data as D  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv2.system import snapshot  # noqa: E402

SNAP = {"voxblink2": {"voice": 32326, "face": 32569}}  # p024 = snapshot s2
OUT = D.REPO / "tailor_v7" / "analysis"
PITCH = D.REPO / "tailor_data" / "pitch"  # one parquet per source: sha1, f0, f0sd, vtl, voiced
FACE_ENC = ("clip_vitl14", "farl_b16", "arcface_r100", "facenet")
TRAIN_IDS_PER_GROUP = {"flag": 10_000, "mav": 10_000, "vox": 3000}  # caps on fitting ids (all FLAG / MAV ids)
CLIPS_PER_ID = 4


# --------------------------------------------------------------------------------- measuring
def _measure(job: tuple[dict, str]) -> dict:
    import parselmouth

    from tailor.extract import load_item

    row, sha1 = job
    it = load_item((row, "vattr"))
    out = {"sha1": sha1, "f0": np.nan, "f0sd": np.nan, "vtl": np.nan, "voiced": 0.0, "err": it.get("error", "")}
    if out["err"] or it.get("wav") is None:
        return out
    try:
        snd = parselmouth.Sound(np.asarray(it["wav"], np.float64), sampling_frequency=16000)
        p = snd.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=400.0)
        f = p.selected_array["frequency"]
        v = f > 0
        out["voiced"] = float(v.mean()) if len(f) else 0.0
        if v.sum() >= 10:
            st = 12 * np.log2(f[v] / 100.0)
            out["f0"], out["f0sd"] = float(np.median(st)), float(np.std(st))
            fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5250.0)
            ts = p.xs()[v]
            F = np.array([[fm.get_value_at_time(i, t) for t in ts] for i in (1, 2, 3, 4)])
            med = np.nanmedian(F, axis=1)
            if np.isfinite(med).all():
                k = (2 * np.arange(1, 5) - 1) / 2.0
                dF = float((k * med).sum() / (k * k).sum())
                out["vtl"] = 35000.0 / (2 * dF)
    except Exception as e:  # noqa: BLE001
        out["err"] = f"{type(e).__name__}: {e}"
    return out


def needed() -> pd.DataFrame:
    """(source, sha1, role) of every voice the experiment needs: CV trial voices, training sample, dev voices."""
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        vr = D.rows_table("voice")
    cv = vr.iloc[np.unique(trials.voice)][["source", "sha1"]].assign(role="cv")
    tr = vr[~vr.identity.isin(held) & ~vr.aug.to_numpy()]
    dom = tr.source.map(SP._domain)
    rng = np.random.default_rng(0)
    keep = []
    for g, cap in TRAIN_IDS_PER_GROUP.items():
        ids = np.array(sorted(tr.identity[dom == g].unique()))
        keep += rng.choice(ids, size=min(cap, len(ids)), replace=False).tolist()
    tr = tr[tr.identity.isin(set(keep))].sample(frac=1, random_state=0).groupby("identity").head(CLIPS_PER_ID)
    fit = tr[["source", "sha1"]].assign(role="fit")
    dev = D.dev_pairs()[["voice_sha1"]].drop_duplicates().rename(columns={"voice_sha1": "sha1"})
    dev = dev.assign(source="challenge", role="dev")
    return pd.concat([cv, fit, dev], ignore_index=True)


def measure(workers: int = 4) -> None:
    need = needed()
    print(need.groupby(["role", "source"]).size().to_string(), flush=True)
    PITCH.mkdir(parents=True, exist_ok=True)
    for src, sub in need.groupby("source"):
        path = PITCH / f"{src}.parquet"
        have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["sha1"])
        todo = sorted(set(sub.sha1) - set(have.sha1))
        if not todo:
            continue
        man = pd.read_parquet(D.FEAT / src / "manifest.parquet")
        items = pd.read_parquet(D.FEAT / src / "items_voice.parquet", columns=["uid", "sha1"]).drop_duplicates("sha1")
        uid = items.set_index("sha1").uid.reindex(todo)
        rows = man.set_index("uid").reindex(uid.to_numpy()).reset_index()
        jobs = [(r, s) for r, s in zip(rows.to_dict("records"), todo, strict=True)]
        print(f"{src}: {len(jobs)} clips to measure", flush=True)
        res = []
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(_measure, jobs, chunksize=8)):
                res.append(r)
                if (i + 1) % 2000 == 0 or i + 1 == len(jobs):
                    df = pd.concat([have, pd.DataFrame(res)], ignore_index=True)
                    df.to_parquet(path, index=False)
                    print(f"  {src} {i + 1}/{len(jobs)}", flush=True)


def pitch(sources: np.ndarray, sha1: np.ndarray, col: str) -> np.ndarray:
    out = np.full(len(sha1), np.nan, np.float32)
    for src in np.unique(sources):
        m = sources == src
        t = pd.read_parquet(PITCH / f"{src}.parquet").drop_duplicates("sha1").set_index("sha1")[col]
        out[m] = t.reindex(sha1[m]).to_numpy(np.float32)
    return out


# --------------------------------------------------------------------------------- face -> pitch
def fit(lam: float = 10.0) -> dict:
    """Ridge face embedding -> identity-mean voice f0 / vtl, TRAINING ids only; held-out accuracy printed."""
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        vr, fr = D.rows_table("voice"), D.rows_table("face")
    need = needed()
    fitv = need[need.role == "fit"]
    vid = vr.set_index(["source", "sha1"]).identity
    ident = vid.reindex(pd.MultiIndex.from_frame(fitv[["source", "sha1"]])).to_numpy()
    model = {}
    rng = np.random.default_rng(0)
    for col in ("f0", "vtl"):
        y = pd.Series(pitch(fitv.source.to_numpy(), fitv.sha1.to_numpy(), col), index=ident).dropna()
        y = y.groupby(level=0).mean()
        f = fr[fr.identity.isin(y.index) & ~fr.aug.to_numpy()].sample(frac=1, random_state=0).groupby("identity").head(4)
        x = np.concatenate([D.features(s, list(FACE_ENC), g.sha1.to_numpy()) for s, g in f.groupby("source", sort=False)])
        ids = np.concatenate([g.identity.to_numpy() for _, g in f.groupby("source", sort=False)])
        x = np.asarray(x, np.float64)
        t = y.reindex(ids).to_numpy()
        mu, tm = x.mean(0), t.mean()
        xc = x - mu
        w = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ (t - tm))
        resid = float(np.std(t - (xc @ w + tm)))
        model[col] = {"w": w.astype(np.float32), "mu": mu.astype(np.float32), "b": float(tm), "sd": resid}
        print(f"{col}: {len(y)} training ids, {len(x)} faces, train residual sd {resid:.3f}", flush=True)
        del x, xc
        _ = rng
    np.save(OUT / "e5_model.npy", model, allow_pickle=True)
    return model


def face_pred(model: dict, col: str, sources: np.ndarray, sha1: np.ndarray) -> np.ndarray:
    m = model[col]
    out = np.zeros(len(sha1), np.float32)
    for src in np.unique(sources):
        k = sources == src
        out[k] = (D.features(src, list(FACE_ENC), sha1[k]) - m["mu"]) @ m["w"] + m["b"]
    return out


# --------------------------------------------------------------------------------- cue on p024
W_GRID = (0.02, 0.04, 0.06, 0.09, 0.12)


def cue(cv_name: str = "fam6_d1", dev_name: str = "fam6_d1_full_ageall", tag: str = "p024") -> None:
    from e1_cues import cells, find_run

    from tv1 import estimate as E

    model = np.load(OUT / "e5_model.npy", allow_pickle=True).item()
    with snapshot(SNAP):
        held = SP.holdout_ids(0)
        trials = SP.build_trials(held, 0)
        fr, vr = D.rows_table("face"), D.rows_table("voice")
    pairs = D.dev_pairs()
    ch = np.array(["challenge"] * len(pairs))
    sides = {"cv": (fr.source.to_numpy()[trials.face], fr.sha1.to_numpy()[trials.face],
                    vr.source.to_numpy()[trials.voice], vr.sha1.to_numpy()[trials.voice]),
             "dev": (ch, pairs.face_sha1.to_numpy(), ch, pairs.voice_sha1.to_numpy())}
    term = {}
    for k, (fs, fh, vs, vh) in sides.items():
        term[k] = {}
        for col in ("f0", "vtl"):
            gap = np.abs(face_pred(model, col, fs, fh) - pitch(vs, vh, col)) / model[col]["sd"]
            term[k][col] = np.nan_to_num(-gap)
            print(f"{k} {col}: measured for {100 * np.isfinite(gap).mean():.1f}% of pairs", flush=True)
    base = {"cv": np.load(find_run(cv_name) / "cv_sim.npy").astype(np.float64)}
    dv = pd.read_parquet(find_run(dev_name) / "dev_sim.parquet")
    assert (dv.pair_id.to_numpy() == pairs.pair_id.to_numpy()).all()
    base["dev"] = dv.sim.to_numpy(np.float64)

    def score(k, wf, wv):
        return base[k] + wf * term[k]["f0"] + wv * term[k]["vtl"]

    def cv_of(wf, wv):
        return cells(trials, score("cv", wf, wv))["cv_overall"]

    variants = [("p024", (0.0, 0.0))]
    wf = min(W_GRID, key=lambda w: cv_of(w, 0.0))
    variants.append((f"f0, w {wf} (CV)", (wf, 0.0)))
    wv = min(W_GRID, key=lambda w: cv_of(0.0, w))
    variants.append((f"vtl, w {wv} (CV)", (0.0, wv)))
    both = min(((a, b) for a in W_GRID for b in W_GRID), key=lambda ab: cv_of(*ab))
    variants.append((f"f0 w {both[0]} + vtl w {both[1]} (CV)", both))
    rows = []
    (OUT / "e5").mkdir(parents=True, exist_ok=True)
    for i, (name, a) in enumerate(variants):
        r = {"variant": name, **{c: round(v, 2) for c, v in cells(trials, score("cv", *a)).items()}}
        zp = E.write_dev_zip(pd.Series(score("dev", *a), index=pairs.index), pairs, OUT / "e5" / f"{tag}_v{i:02d}.zip")
        r.update({f"est_{c}": round(v, 2) for c, v in E.estimate(zp).items()})
        rows.append(r)
        print(f"{name}: CV {r['cv_overall']} EST {r['est_overall']}", flush=True)
    t = pd.DataFrame(rows)
    ref = t.iloc[0]
    ok = t[(t.est_overall <= ref.est_overall - 0.35) & (t.cv_overall <= ref.cv_overall + 0.10)]
    verdict = f"PASS: {ok.sort_values('est_overall').iloc[0].variant}" if len(ok) else "no variant passes: no pitch cue"
    md = [f"# E5 pitch / vocal-tract cue on {dev_name} ({pd.Timestamp.now():%Y-%m-%d %H:%M})", "",
          "est_*: ground-truth estimator (NOT CodaBench). Same term on every list; weights chosen on local CV.", "",
          t[["variant", "cv_overall", "est_ng_en", "est_ng_bn", "est_g_en", "est_g_bn", "est_overall"]]
          .to_markdown(index=False), "", f"Verdict: {verdict}", "", "Per CV cell:", "",
          t.drop(columns=[c for c in t if c.startswith("est_")]).to_markdown(index=False)]
    (OUT / f"e5_pitch_{tag}.md").write_text("\n".join(md) + "\n")
    print(verdict)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "measure"
    OUT.mkdir(parents=True, exist_ok=True)
    {"measure": measure, "fit": fit, "cue": cue}[cmd]()
