"""tailor_v15 code options, applied by monkeypatching (committed modules stay untouched). Import this module before
training (tailor_v15/run15.py) and before loading such a checkpoint (read.py imports it). Every option is off unless its
config key is present, so older configs and checkpoints behave exactly as before.

model.hidden_face / model.hidden_voice: per-tower hidden width (A1/A2: MLP on one tower only); default model.hidden.
"""
from __future__ import annotations

from tv1 import model as TM

_init = TM.Model.__init__


def _model_init(self, face_dim, voice_dim, n_classes, cfg, centers=(None, None)):
    _init(self, face_dim, voice_dim, n_classes, cfg, centers)
    d = cfg.get("dim", 256)
    if "hidden_face" in cfg:
        self.face = TM.make_tower(face_dim, d, cfg.get("p_in", 0.5), {**cfg, "hidden": cfg["hidden_face"]}, centers[0])
    if "hidden_voice" in cfg:
        self.voice = TM.make_tower(voice_dim, d, cfg.get("p_in_voice", cfg.get("p_in", 0.5)),
                                   {**cfg, "hidden": cfg["hidden_voice"]}, centers[1])


TM.Model.__init__ = _model_init

# ---------------------------------------------------------------------------------------------------------------
# A10 / A11 (voice language robustness), training only:
#   model.w_xl: w      cross-language voice consistency: for batch identities with both English and non-English voice
#                      rows, one row of each language goes through the voice tower; symmetric SupCon between the two
#                      (same identity = positive). 3,387 training identities have both.
#   model.ladv: w      language adversary: gradient reversal (weight w) on the voice tower output, a linear head
#                      predicts English vs other on the same two rows.
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from torch import nn  # noqa: E402

from tv2 import train as TT  # noqa: E402

_CFG = {}
_fit, _aux, _Sampler = TT.fit, TT.aux_losses, TT.Sampler


def _sub(parent, rows, id_index, keep):
    """A Sampler over a subset of rows that shares the parent's feature tensor (no copy)."""
    s = object.__new__(_Sampler)
    rows = rows[keep]
    cls = id_index.get_indexer(rows.identity)
    ok = cls >= 0
    bank_rows, cls = rows.index.to_numpy()[ok], cls[ok]
    order = np.argsort(cls, kind="stable")
    s.rows = torch.as_tensor(bank_rows[order], device=TT.DEV)
    counts = np.bincount(cls, minlength=len(id_index))
    s.count = torch.as_tensor(counts, device=TT.DEV)
    s.start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=TT.DEV)
    s.host, s.x = parent.host, parent.x
    return s


def _sampler(rows, x, id_index, keep):
    s = _Sampler(rows, x, id_index, keep)
    m = _CFG.get("model", {})
    if (m.get("w_xl") or m.get("ladv")) and "english" in rows.columns:
        en = rows.english.to_numpy().astype(bool)
        s.en, s.oth = _sub(s, rows, id_index, keep & en), _sub(s, rows, id_index, keep & ~en)
        s.both = (s.en.count > 0) & (s.oth.count > 0)
    return s


def _fit_wrap(cfg, *a, **k):
    _CFG.clear()
    _CFG.update(cfg)
    try:
        return _fit(cfg, *a, **k)
    finally:
        _CFG.clear()


def _aux_wrap(model, mcfg, f, v, y, xf, xv, tf, tv, fs, vs, sex):
    out = _aux(model, mcfg, f, v, y, xf, xv, tf, tv, fs, vs, sex)
    wx, wl = float(mcfg.get("w_xl", 0.0)), float(mcfg.get("ladv", 0.0))
    if not (wx or wl) or not hasattr(vs, "both"):
        return out
    yb = y[vs.both[y]]
    if len(yb) < 4:
        return out
    ze, zo = model.voice(vs.en.draw(yb)), model.voice(vs.oth.draw(yb))
    if wx:
        tau = TT.temperature(model, mcfg)
        out = out + wx * 0.5 * (TT.contrast(ze, zo, yb, yb, tau) + TT.contrast(zo, ze, yb, yb, tau))
    if wl:
        z = TT.GradReverse.apply(torch.cat([ze, zo]), wl)
        t = torch.cat([torch.ones(len(yb), device=z.device), torch.zeros(len(yb), device=z.device)])
        out = out + Fn.binary_cross_entropy_with_logits(model.lang_adv(z).squeeze(1), t)
    return out


_init2 = TM.Model.__init__


def _model_init2(self, face_dim, voice_dim, n_classes, cfg, centers=(None, None)):
    _init2(self, face_dim, voice_dim, n_classes, cfg, centers)
    if cfg.get("ladv"):
        self.lang_adv = nn.Linear(cfg.get("dim", 256), 1)


import numpy as np  # noqa: E402

TT.fit, TT.aux_losses, TT.Sampler = _fit_wrap, _aux_wrap, _sampler
TM.Model.__init__ = _model_init2

# ---------------------------------------------------------------------------------------------------------------
# Snapshots for the early-stopping study (2026-11-14 16:45; USER: "use the val set to early stop? and eval est too"):
#   train.snap_every: N   every N optimizer steps, a CPU copy of the weights is kept; after fit they are written to
#                         tailor_data/work/v15/snaps/<run name>/seed<s>_step<t>.pt (same format as models/seed<s>.pt).
#                         Copies only: the training stream (random draws, updates) is unchanged.
import os  # noqa: E402
from pathlib import Path  # noqa: E402

SNAP_ROOT = Path(__file__).resolve().parent.parent / "tailor_data" / "work" / "v15" / "snaps"
_SNAP = {"n": 0, "keep": []}
_aux2 = TT.aux_losses


def _aux_snap(model, mcfg, *a, **k):
    every = int(_CFG.get("train", {}).get("snap_every", 0) or 0)
    if every:
        if _SNAP["n"] and _SNAP["n"] % every == 0:
            _SNAP["keep"].append((_SNAP["n"], {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}))
        _SNAP["n"] += 1
    return _aux2(model, mcfg, *a, **k)


_fit2 = TT.fit


def _fit_snap(cfg, fbank, vbank, held, seed, log=print):
    _SNAP["n"], _SNAP["keep"] = 0, []
    model, id_index = _fit2(cfg, fbank, vbank, held, seed, log=log)
    if _SNAP["keep"]:
        d = SNAP_ROOT / cfg["name"]
        d.mkdir(parents=True, exist_ok=True)
        # train.snap_save: false (11-15 05:40, USER "just calculate at that point"): CV per step only, no weight files
        if cfg["train"].get("snap_save", True):
            for t, st in _SNAP["keep"]:
                torch.save({"state": st, "cfg": cfg, "seed": seed, "id_index": list(id_index)}, d / f"seed{seed}_step{t}.pt")
            log(f"  snapshots: {len(_SNAP['keep'])} written to {d}")
        if cfg["train"].get("snap_eval"):  # PLAN_B (11-15 15:30): eval sims per snapshot + final, no weight files
            _snap_eval(cfg, model, id_index, fbank, vbank, seed, log)
        if held:  # fold runs: held-out-identity CV (training data only) per snapshot and for the final weights
            import json

            from tv1 import data as D
            from tv1 import split as SP
            from tv1.run import cv_from_scores
            from tv2.run import sims

            trials, pairs = SP.build_trials(held, cfg.get("split_seed", 0)), D.dev_pairs()
            final = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            cv = {}
            for t, st in _SNAP["keep"] + [(int(cfg["train"].get("steps", 0)), None)]:
                model.load_state_dict(final if st is None else st)
                model.eval()
                c, _ = sims(cfg, model, id_index, fbank, vbank, held, trials, pairs)
                cv[t] = cv_from_scores(c, trials)
            model.load_state_dict(final)
            (d / f"cv_seed{seed}.json").write_text(json.dumps(cv, indent=1))
            log(f"  snapshot CV: " + " ".join(f"{t}:{v['cv_overall']:.2f}" for t, v in cv.items()))
    _SNAP["keep"] = []
    return model, id_index


TT.aux_losses, TT.fit = _aux_snap, _fit_snap


# ---------------------------------------------------------------------------------------------------------------
# PLAN_B (2026-11-15 15:30; USER "Start the execution"):
#   train.snap_eval: true   after fit, the eval similarity of every kept snapshot and of the final weights is written to
#                           tailor_data/work/v15/heads/<run name>/seed<s>_step<t>.npy, scored exactly as p0/heads.py
#                           (= eval_fam.eval_sim per seed). Uses eval INPUTS only. Scoring happens after the seed's
#                           training ends (fit re-seeds at its start), so the training stream is unchanged.
#   train.lr_floor: f       LR multiplier after warmup = f + (1 - f) * cosine (f = 1: constant LR). Default 0 = as before.
HEADS_ROOT = SNAP_ROOT.parent / "heads"
_cos = TT.cosine_schedule


def _cos_floor(step, total, warmup):
    f = float(_CFG.get("train", {}).get("lr_floor", 0.0) or 0.0)
    c = _cos(step, total, warmup)
    return c if (not f or step < warmup) else f + (1.0 - f) * c


TT.cosine_schedule = _cos_floor


def _snap_eval(cfg, model, id_index, fbank, vbank, seed, log):
    import numpy as _np
    import pandas as pd

    from tv1 import data as D
    from tv1 import score as S
    from tv1 import split as SP
    from tv1.train import project
    from tv2 import evallists as EL

    out = HEADS_ROOT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    ev = EL.pairs("eval")
    efu, evu = ev.face_sha1.unique(), ev.voice_sha1.unique()
    efx = D.features("lists_eval", list(cfg["face"]), efu).astype(_np.float32)
    evx = D.features("lists_eval", list(cfg["voice"]), evu).astype(_np.float32)
    held_s = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))  # as eval_fam / tv2.system score
    final = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    for t, st in _SNAP["keep"] + [(int(cfg["train"].get("steps", 0)), None)]:
        model.load_state_dict(final if st is None else st)
        model.eval()
        with torch.no_grad():
            sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(id_index), held_s)
            sim = sc.dev(ev, pd.Index(efu), project(model.face, efx), pd.Index(evu), project(model.voice, evx),
                         source="lists_eval").to_numpy()
        _np.save(out / f"seed{seed}_step{t}.npy", sim.astype(_np.float32))
    model.load_state_dict(final)
    log(f"  snap_eval: {len(_SNAP['keep']) + 1} heads -> {out}")
