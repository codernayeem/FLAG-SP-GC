"""Fine-tune WeSpeaker ResNet-34 inside the voice branch of a tailor_v2 head (phase 4, voice side).

python -m tv2.ft_voice cfg.yaml [--name X] [--set k=v ...] [--no-est]

cfg = a tv2 head config (R1m recipe: shares, InfoNCE) whose voice list contains wespeaker_r34, plus
cfg["ft"]: {lr: 1e-5, wd: 0.01, crop: 200, train_last: 0, save: false}
  lr 0 = the frozen twin (same r34 recomputation from the fbank dump, no weight update): the fair baseline.
  train_last 0 = every r34 layer trainable; N > 0 = only the last N parameterised modules (8 = stage 4 + embedding).
The r34 block of each voice row is recomputed from tv2.dump_voices (4 s of VAD speech): training uses random `crop`
frame windows, CV and dev use the centre of the speech (length bucketed to multiples of 50 frames, at most 400).
Other voice blocks stay cached embeddings. One seed per run (`seed`), CV v3 + estimator as tv2.run.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import yaml
from tv1 import data as D
from tv1 import estimate as E
from tv1 import score as S
from tv1 import split as SP
from tv1.model import Model, cosine_schedule
from tv1.run import cv_from_scores, set_key
from tv1.train import DEV, Sampler, make_center, project

from tv2.dump_voices import T, Voices, cmn, speech_fbank
from tv2.run import ROOT, append_row, summary
from tv2.train import group, identity_weights, masked_supcon, subsample_ids

ENC = "wespeaker_r34"
DEV_FB = D.REPO / "tailor_data" / "voices" / "dev_fb400.npz"


class R34(torch.nn.Module):
    def __init__(self, train_last: int = 0):
        super().__init__()
        from tailor.encoders import WeSpeakerTorch

        self.net = WeSpeakerTorch(ENC).model.float()
        params = list(self.net.named_parameters())
        if train_last:
            mods = list(dict.fromkeys(n.rsplit(".", 1)[0] for n, _ in params))
            keep = set(mods[-train_last:])
            for n, p in params:
                p.requires_grad_(n.rsplit(".", 1)[0] in keep)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, fb: torch.Tensor) -> torch.Tensor:
        """fb: (n, frames, 80) raw fbank on the GPU -> L2-normalised r34 embedding (float32).
        Training: chunks of 128 clips with activation checkpointing (512 x 200 frames held about 10 GB of activations,
        which with the face bank overflowed the 12 GB GPU into shared memory: 73 clips/s)."""

        def one(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.net(cmn(x.float())).float()

        if self.training and torch.is_grad_enabled():
            e = torch.cat([torch.utils.checkpoint.checkpoint(one, c, use_reentrant=False) for c in fb.split(128)])
        else:
            e = one(fb)
        return F.normalize(e, dim=-1)


def slice_of(encoders: list[str]) -> tuple[int, int, int]:
    emb = [e for e in encoders if e not in D.ATTR]
    start = 0
    for e in emb:
        d = D.cache_emb("challenge", e).shape[1]
        if e == ENC:
            return start, start + d, len(emb)
        start += d
    raise KeyError(ENC)


def eval_crops(recs: np.ndarray, frames: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Centre crop of the speech, length = min(frames, T) rounded down to 50 (at least 100); grouped by length."""
    L = np.maximum(100, (np.minimum(frames, T) // 50) * 50)
    out = []
    for n in np.unique(L):
        j = np.flatnonzero(L == n)
        valid = np.maximum(np.minimum(frames[j], T), n)
        s = (valid - n) // 2
        out.append((j, np.stack([recs[i, a : a + n] for i, a in zip(j, s, strict=True)])))
    return out


@torch.no_grad()
def embed(net: R34, recs: np.ndarray, frames: np.ndarray, batch: int = 512) -> np.ndarray:
    net.eval()
    z = np.zeros((len(recs), 256), np.float32)
    for j, x in eval_crops(recs, frames):
        for a in range(0, len(j), batch):
            z[j[a : a + batch]] = net(torch.as_tensor(x[a : a + batch], device=DEV)).cpu().numpy()
    return z


class FTV:
    """Array-like voice input: cached bank rows with the r34 slice recomputed from the fbank dump."""

    def __init__(self, base, slots: np.ndarray, frames: np.ndarray, voices: Voices, net: R34, sl, chunk: int = 8192):
        self.base, self.slots, self.frames, self.voices, self.net, self.sl, self.chunk = base, slots, frames, voices, net, sl, chunk
        self.shape = base.shape

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, rows) -> np.ndarray:
        rows = np.arange(len(self))[rows] if isinstance(rows, slice) else np.asarray(rows)
        x = np.asarray(self.base[rows], np.float32)
        a, b, k = self.sl
        ok = np.flatnonzero(self.slots[rows] >= 0)
        for i in range(0, len(ok), self.chunk):
            j = ok[i : i + self.chunk]
            r = rows[j]
            x[j, a:b] = embed(self.net, self.voices.get(self.slots[r]), self.frames[r]) / math.sqrt(k)
        return x


def dev_fbanks(sha1: np.ndarray, workers: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """fbank records of dev voices (computed once, cached in DEV_FB), in the order of `sha1`."""
    import multiprocessing as mp

    if DEV_FB.exists():
        z = np.load(DEV_FB, allow_pickle=True)  # our own cache (early versions stored sha1 as objects)
        have = pd.Index(z["sha1"])
        if set(sha1) <= set(have):
            i = have.get_indexer(sha1)
            return z["fb"][i], z["frames"][i]
    from tailor.extract import _init_worker

    man = pd.read_parquet(D.FEAT / "challenge" / "manifest.parquet")
    man = man[man.modality == "voice"].drop_duplicates("sha1").set_index("sha1")
    rows = [{**man.loc[s].to_dict(), "uid": man.loc[s, "uid"], "sha1": s} for s in sha1]
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
        res = pool.map(_dev_one, rows, chunksize=8)
    fb = np.stack([r[0] for r in res])
    frames = np.array([r[1] for r in res], np.int64)
    np.savez(DEV_FB, sha1=np.asarray(sha1, dtype=str), fb=fb, frames=frames)
    return fb, frames


def _dev_one(row: dict):
    from tailor.extract import load_item

    out = load_item((row, "vattr"))
    if out.get("error"):
        raise RuntimeError(f"{row['sha1']}: {out['error']}")
    return speech_fbank(out["wav"])


def fit_ft(cfg: dict, fbank, vbank, held: set[str], voices: Voices, slots, frames, log=print):
    tcfg, mcfg, fcfg = cfg["train"], cfg["model"], cfg["ft"]
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fr, vr = fbank.rows.reset_index(drop=True), vbank.rows.reset_index(drop=True)
    excl = set(tcfg.get("exclude", []))
    use_aug = tcfg.get("aug", True)
    fkeep = ~fr.identity.isin(held).to_numpy() & (use_aug | ~fr.aug.to_numpy()) & ~fr.source.map(group).isin(excl).to_numpy()
    vkeep = ~vr.identity.isin(held).to_numpy() & (use_aug | ~vr.aug.to_numpy()) & ~vr.source.map(group).isin(excl).to_numpy()
    vkeep &= slots >= 0  # rows without an fbank record (dump errors, newer voxblink2 clips) are not trained on
    id_index = pd.Index(sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep])))
    if tcfg.get("id_frac"):
        id_index = subsample_ids(vr[vkeep], id_index, tcfg["id_frac"])
    w = identity_weights(vr[vkeep], id_index, tcfg)
    batch, steps = min(tcfg.get("batch", 512), int((w > 0).sum())), tcfg.get("steps", 4000)
    warm = tcfg.get("warmup", 200)
    warm = int(warm * steps) if warm < 1 else int(warm)
    fs = Sampler(fr, fbank.x, id_index, fkeep)
    # voice rows per identity on the CPU (loader thread)
    vrows = np.flatnonzero(vkeep)
    vcls = id_index.get_indexer(vr.identity.to_numpy()[vrows])
    vrows, vcls = vrows[vcls >= 0], vcls[vcls >= 0]
    o = np.argsort(vcls, kind="stable")
    vrows, vcls = vrows[o], vcls[o]
    vcount = np.bincount(vcls, minlength=len(id_index))
    vstart = np.concatenate([[0], np.cumsum(vcount)[:-1]])

    centers = (None, None)
    if mcfg.get("center", True):
        centers = (make_center(cfg["face"], fbank, fkeep), make_center(cfg["voice"], vbank, vkeep))
    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(id_index), {**mcfg, "w_cls": 0.0}, centers).to(DEV)
    net = R34(fcfg.get("train_last", 0)).to(DEV)
    a, b, k = slice_of(cfg["voice"])
    lr_ft = float(fcfg.get("lr", 1e-5))  # --set ft.lr=1e-5 arrives as a string (YAML 1.1)
    groups = [{"params": model.parameters(), "lr": tcfg.get("lr", 1e-3), "weight_decay": tcfg.get("wd", 1e-4)}]
    if lr_ft > 0:
        groups.append({"params": net.trainable(), "lr": lr_ft, "weight_decay": float(fcfg.get("wd", 0.01))})
    else:
        net.requires_grad_(False)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, max(1, warm)))
    crop, tau = fcfg.get("crop", 200), mcfg.get("tau", 0.07)

    q: queue.Queue = queue.Queue(maxsize=6)

    def loader():
        for _ in range(steps):
            y = rng.choice(len(id_index), size=batch, replace=False, p=w)
            r = vrows[vstart[y] + (rng.random(batch) * vcount[y]).astype(np.int64)]
            o = np.argsort(r)
            base = np.empty((batch, vbank.x.shape[1]), np.float32)
            base[o] = vbank.x[r[o]]
            rec = voices.get(slots[r])
            valid = np.minimum(frames[r], T)
            st = (rng.random(batch) * np.maximum(valid - crop, 0)).astype(np.int64)
            fb = np.stack([rec[i, s : s + crop] for i, s in enumerate(st)])
            q.put((y, torch.from_numpy(base).pin_memory(), torch.from_numpy(fb).pin_memory()))

    th = threading.Thread(target=loader, daemon=True)
    th.start()
    model.train()
    net.train(lr_ft > 0)
    t0, waited = time.time(), 0.0
    for step in range(steps):
        tw = time.time()
        y, base, fb = q.get()
        waited += time.time() - tw
        yt = torch.as_tensor(y, device=DEV)
        xv = base.to(DEV, non_blocking=True)
        if lr_ft > 0:
            z = net(fb.to(DEV, non_blocking=True))
        else:
            with torch.no_grad():
                z = net(fb.to(DEV, non_blocking=True))
        xv = torch.cat([xv[:, :a], z / math.sqrt(k), xv[:, b:]], 1)
        f, v = model.face(fs.draw(yt)), model.voice(xv)
        loss = masked_supcon(f, v, yt, tau)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, steps // 8) == 0:
            el = time.time() - t0
            log(f"  step {step + 1}/{steps} loss={float(loss):.3f} ({el:.0f}s, {(step + 1) * batch / el:.0f} clips/s, "
                f"loader wait {waited:.0f}s, gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)")
    model.eval()
    net.eval()
    return model, net, id_index, (a, b, k)


def run(cfg: dict, log=print, estimate: bool = True) -> dict:
    t0 = time.time()
    name = cfg["name"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    fe, ve = tuple(cfg["face"]), tuple(cfg["voice"])
    fbank, vbank = D.bank("face", fe), D.bank("voice", ve)
    held = SP.holdout_ids(cfg.get("split_seed", 0))
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    train_held = held if cfg.get("holdout", True) else set()
    voices = Voices()
    vr = vbank.rows.reset_index(drop=True)
    slots = voices.slots(vr.source.to_numpy(), vr.sha1.to_numpy())
    idx = pd.read_parquet(Path(str(voices.mm.filename)).with_name("fb400_index.parquet"))
    frames = np.full(len(vr), T, np.int64)
    frames[slots >= 0] = idx.set_index("slot").frames.reindex(slots[slots >= 0]).to_numpy()
    log(f"[{name}] FT voice {ENC} {cfg['ft']}; face {fe} {fbank.x.shape}, voice {ve} {vbank.x.shape}, "
        f"fbank rows {int((slots >= 0).sum())}/{len(vr)}")
    if cfg["ft"].get("load"):  # evaluate a saved run (model.pt of an earlier ft_voice run) without training
        from tv2.system import load_model

        ck = torch.load(cfg["ft"]["load"], map_location="cpu", weights_only=False)
        model = load_model({"state": ck["head"], "cfg": ck["cfg"], "id_index": ck["id_index"]})
        net = R34(ck["cfg"]["ft"].get("train_last", 0)).to(DEV)
        net.load_state_dict(ck["r34"])
        net.eval()
        id_index, sl = pd.Index(ck["id_index"]), slice_of(cfg["voice"])
        log(f"[{name}] loaded {cfg['ft']['load']}")
    else:
        model, net, id_index, sl = fit_ft(cfg, fbank, vbank, train_held, voices, slots, frames, log)
    if cfg["ft"].get("save") and not cfg["ft"].get("load"):
        torch.save({"head": model.state_dict(), "r34": net.state_dict(), "cfg": cfg, "id_index": list(id_index)},
                   out / "model.pt")
    ftv = D.Bank(FTV(vbank.x, slots, frames, voices, net, sl), vbank.rows)
    # CV: every trial voice recomputed (held-out rows all have fbank records once the dump is complete)
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    ff = np.zeros((len(fbank.x), model.face.net[-1].out_features), np.float32)
    vv = np.zeros((len(vbank.x), model.voice.net[-1].out_features), np.float32)
    ff[fi] = project(model.face, fbank.x[fi])
    vv[vi] = project(model.voice, ftv.x[vi])
    scoring = S.Scorer(cfg.get("score", {}), model, fbank, ftv, id_index, held)
    cv_sim = np.asarray(scoring.cv(ff[trials.face], vv[trials.voice], trials), np.float64)
    np.save(out / "cv_sim.npy", cv_sim.astype(np.float32))
    res = {"cv": cv_from_scores(cv_sim, trials), "cv_valid": bool(cfg.get("holdout", True)),
           "cv_rows_missing_fbank": int((slots[vi] < 0).sum())}
    pairs = D.dev_pairs()
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dvx = D.dev_features("voice", ve, vu)
    dfb, dfr = dev_fbanks(vu)
    a, b, k = sl
    dvx[:, a:b] = embed(net, dfb, dfr) / math.sqrt(k)
    dev = scoring.dev(pairs, pd.Index(fu), project(model.face, D.dev_features("face", fe, fu)), pd.Index(vu),
                      project(model.voice, dvx)).to_numpy(np.float64)
    pairs.assign(sim=dev)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
    if estimate:
        zp = E.write_dev_zip(pd.Series(dev, index=pairs.index), pairs, out / f"{name}.zip")
        res["est"] = E.estimate(zp)
        res["zip"] = str(zp.relative_to(D.REPO))
    res["minutes"] = (time.time() - t0) / 60
    (out / "result.json").write_text(json.dumps(res, indent=1))
    append_row(stamp, name, cfg, res)
    log(summary(name, res))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--name")
    ap.add_argument("--no-est", action="store_true")
    a = ap.parse_args()
    cfg = copy.deepcopy(yaml.safe_load(Path(a.config).read_text()))
    for kv in a.set:
        kk, v = kv.split("=", 1)
        set_key(cfg, kk, v)
    if a.name:
        cfg["name"] = a.name
    run(cfg, estimate=not a.no_est)


if __name__ == "__main__":
    main()
