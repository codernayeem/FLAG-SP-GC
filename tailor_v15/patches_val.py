"""Validation-set study (11-17 PLAN_V; USER: "eval-like validation set (or with cv type too)"; steps and cues matter).
Loaded after patches.py. Wherever train.snap_eval writes the eval similarity of a snapshot, this also writes the DEV
similarity of the same snapshot (organiser dev lists, scored exactly as tv2.run.sims does for dev) to
    tailor_data/work/v15/val/<run name>/dev_seed<s>_step<t>.npy     (order = tv1.data.dev_pairs())
and, for fold runs (holdout identities), the per-trial similarity of the held-out training trials of every snapshot:
    tailor_data/work/v15/val/<run name>/cv_seed<s>_step<t>.npy      (order = tv1.split.build_trials(held, split_seed))
Eval heads go to val/heads/<run name>/ (not the pool); a rerun of a cached recipe must match the cache
exactly (determinism check). Scoring happens after the seed's training ends, so the training stream is unchanged (heads stay bit-identical)."""
import os

import numpy as np
import pandas as pd
import torch

import patches as P

VAL_ROOT = P.SNAP_ROOT.parent / "val"
P.HEADS_ROOT = VAL_ROOT / "heads"  # eval heads of these reruns stay out of the selection pool (they repeat cached heads)
_snap_eval0 = P._snap_eval


def _trial_files(fbank, vbank, held, log):
    """Every val/trials/<name>.parquet (cell, face_source, face_sha1, voice_source, voice_sha1, label) as Trials on
    this run's banks; a file whose rows are missing from the banks or not all held out is skipped (logged)."""
    from tv1 import split as SP

    out = []
    only = os.environ.get("VAL_TRIALS")  # 11-18: e.g. "v2k10" (speed: score only these trial files)
    for f in sorted((VAL_ROOT / "trials").glob("*.parquet")):
        if only and f.stem not in only.split(","):
            continue
        t = pd.read_parquet(f)
        fk = pd.Series(np.arange(len(fbank.rows)), index=pd.MultiIndex.from_arrays([fbank.rows.source, fbank.rows.sha1]))
        vk = pd.Series(np.arange(len(vbank.rows)), index=pd.MultiIndex.from_arrays([vbank.rows.source, vbank.rows.sha1]))
        fk, vk = fk[~fk.index.duplicated()], vk[~vk.index.duplicated()]
        fi = fk.reindex(pd.MultiIndex.from_arrays([t.face_source, t.face_sha1])).to_numpy()
        vi = vk.reindex(pd.MultiIndex.from_arrays([t.voice_source, t.voice_sha1])).to_numpy()
        ok_ids = set(fbank.rows.identity.to_numpy()[fi[~np.isnan(fi)].astype(int)]) <= held
        if np.isnan(fi).any() or np.isnan(vi).any() or not ok_ids:
            log(f"  snap_val: SKIP trials {f.name} (missing rows {int(np.isnan(fi).sum() + np.isnan(vi).sum())}, held {ok_ids})")
            continue
        out.append((f.stem, SP.Trials(t.cell.to_numpy(), fi.astype(np.int64), vi.astype(np.int64), t.label.to_numpy(np.int8))))
    return out


def _snap_val(cfg, model, id_index, fbank, vbank, seed, log):
    _snap_eval0(cfg, model, id_index, fbank, vbank, seed, log)
    from tv1 import data as D
    from tv1 import score as S
    from tv1 import split as SP
    from tv1.train import project

    out = VAL_ROOT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    pairs = D.dev_pairs()
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dfx = D.dev_features("face", tuple(cfg["face"]), fu)
    dvx = D.dev_features("voice", tuple(cfg["voice"]), vu)
    held_s = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
    fold = bool(cfg.get("holdout", True))
    trials = SP.build_trials(held_s, cfg.get("split_seed", 0)) if fold else None
    extra = _trial_files(fbank, vbank, held_s, log) if fold else []
    final = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    for t, st in P._SNAP["keep"] + [(int(cfg["train"].get("steps", 0)), None)]:
        model.load_state_dict(final if st is None else st)
        model.eval()
        with torch.no_grad():
            sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(id_index), held_s)
            if not os.environ.get("VAL_NODEV"):  # 11-18: speed switch for fold-only family runs
                dev = sc.dev(pairs, pd.Index(fu), project(model.face, dfx), pd.Index(vu), project(model.voice, dvx))
                np.save(out / f"dev_seed{seed}_step{t}.npy", dev.to_numpy(np.float32))
            if fold and not os.environ.get("VAL_NOCV"):
                fi, vi = np.unique(trials.face), np.unique(trials.voice)
                ff = np.zeros((len(fbank.x), model.face.out_dim), np.float32)
                vv = np.zeros((len(vbank.x), model.voice.out_dim), np.float32)
                ff[fi] = project(model.face, fbank.x[fi])
                vv[vi] = project(model.voice, vbank.x[vi])
                cv = sc.cv(ff[trials.face], vv[trials.voice], trials)
                np.save(out / f"cv_seed{seed}_step{t}.npy", np.asarray(cv, np.float32))
            if fold:
                for name, tr in extra:  # eval-like trial files (p0/v2trials.py), same scorer
                    ff = np.zeros((len(fbank.x), model.face.out_dim), np.float32)
                    vv = np.zeros((len(vbank.x), model.voice.out_dim), np.float32)
                    ff[np.unique(tr.face)] = project(model.face, fbank.x[np.unique(tr.face)])
                    vv[np.unique(tr.voice)] = project(model.voice, vbank.x[np.unique(tr.voice)])
                    s2 = sc.cv(ff[tr.face], vv[tr.voice], tr)
                    np.save(out / f"{name}_seed{seed}_step{t}.npy", np.asarray(s2, np.float32))
    model.load_state_dict(final)
    log(f"  snap_val: dev{' + cv' if fold else ''} sims of {len(P._SNAP['keep']) + 1} heads -> {out}")


P._snap_eval = _snap_val
