"""Fine-tune the last blocks of FaceNet (InceptionResnetV1, VGGFace2) inside the face branch of a tailor_v2 head.

python -m tv2.ft_face trunk [--workers 8]          # once: frozen trunk activations of every dumped face row
python -m tv2.ft_face run cfg.yaml [--name X] [--set k=v ...] [--no-est]

Trunk cache: FaceNet up to mixed_7a stays frozen. Its output (1792 x 3 x 3, float16, 32 KB per face) is computed once
for every row of the JPEG dump (tv1.dump_faces: r224, JPEG q95; PIL decode + PIL bilinear 160 as the tailor_v0 facenet
recipe), so a run only computes the tail (repeat_3, block8, pool, last_linear, last_bn) and costs about as much as a
head run. BatchNorm statistics and dropout stay frozen (eval mode) in every module.

cfg = a tv2 head config whose face list contains facenet, plus cfg["ft"]:
  train: none          none | head (last_linear + last_bn) | block8 (+ head) | r3_1 / r3_2 / r3_5 (+ the last 1/2/5
                       repeat_3 blocks). none = the frozen twin (same JPEG path, no update): the fair baseline.
  init: null           run dir of an earlier `train: none` run: LP-FT (the head starts from the head trained on frozen
                       features, seed by seed); null = head trained from scratch together with the tail.
  lr: 1e-5, wd: 0.0    tail optimiser (AdamW); the head uses train.lr / train.wd unless head_lr is given
  l2sp: 0.0            + l2sp * sum ||theta - theta_pretrained||^2 over the trainable tail (L2-SP)
  distill: 0.0         + distill * mean(1 - cos(z, z_pretrained)) over the batch (keeps the embedding near FaceNet's)
  wise: [1.0]          also evaluate theta_0 + a (theta - theta_0) for the tail AND the head (WiSE-FT; theta_0 = the
                       init head + pretrained tail, so a < 1 needs init)
Training rows are cut to the rows the trunk cache holds (tv2.system.snapshot on voxblink2), so every run, twin or
fine-tuned, sees the same data. Seeds: cfg["seeds"] from cfg["seed"], similarities averaged as tv2.run.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import multiprocessing as mp
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from tv1 import data as D
from tv1 import estimate as E
from tv1 import score as S
from tv1 import split as SP
from tv1.dump_faces import OUT as IMG
from tv1.dump_faces import Faces, encode
from tv1.model import Model, cosine_schedule
from tv1.run import cv_from_scores, set_key, summary
from tv1.train import DEV, Sampler, make_center, project

from tv2.run import ROOT, append_row
from tv2.system import snapshot
from tv2.train import group, identity_weights, masked_supcon

ENC = "facenet"
TRUNK = IMG / "facenet_trunk.f16"
TRUNK_INDEX = IMG / "facenet_trunk_index.parquet"
TRUNK_META = IMG / "facenet_trunk.json"
DEV_TRUNK = IMG / "dev_facenet_trunk.npz"
SHAPE = (1792, 3, 3)
TAIL = ("repeat_3", "block8", "last_linear", "last_bn")
TRAIN_SETS = {
    "none": [],
    "head": ["last_linear", "last_bn"],
    "block8": ["block8", "last_linear", "last_bn"],
    "r3_1": ["repeat_3.4", "block8", "last_linear", "last_bn"],
    "r3_2": ["repeat_3.3", "repeat_3.4", "block8", "last_linear", "last_bn"],
    "r3_5": ["repeat_3", "block8", "last_linear", "last_bn"],
}


class FaceNet(torch.nn.Module):
    """InceptionResnetV1 split into a frozen trunk (input -> mixed_7a) and a partly trainable tail."""

    def __init__(self, train: str = "none"):
        super().__init__()
        from facenet_pytorch import InceptionResnetV1

        self.m = InceptionResnetV1(pretrained="vggface2")
        self.m.requires_grad_(False)
        for name in TRAIN_SETS[train]:
            self.m.get_submodule(name).requires_grad_(True)
        super().train(False)

    def train(self, mode: bool = True):  # BatchNorm statistics and dropout always frozen
        return super().train(False)

    def trainable(self) -> list[torch.nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def tail_state(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.m.state_dict().items() if k.startswith(TAIL)}

    @torch.no_grad()
    def trunk(self, img: torch.Tensor) -> torch.Tensor:
        """img: uint8 (n, 160, 160, 3) on the GPU -> (n, 1792, 3, 3) float32."""
        m = self.m
        x = (img.permute(0, 3, 1, 2).float() / 255.0 - 0.5) / 0.5
        for mod in (m.conv2d_1a, m.conv2d_2a, m.conv2d_2b, m.maxpool_3a, m.conv2d_3b, m.conv2d_4a, m.conv2d_4b,
                    m.repeat_1, m.mixed_6a, m.repeat_2, m.mixed_7a):
            x = mod(x)
        return x

    def tail(self, h: torch.Tensor) -> torch.Tensor:
        """(n, 1792, 3, 3) -> L2-normalised 512-d embedding (float32)."""
        m = self.m
        x = m.avgpool_1a(m.block8(m.repeat_3(h.float())))
        return F.normalize(m.last_bn(m.last_linear(x.flatten(1))), dim=1)


def _prep(jpegs: list[bytes]) -> np.ndarray:
    from PIL import Image

    out = np.empty((len(jpegs), 160, 160, 3), np.uint8)
    for i, b in enumerate(jpegs):
        out[i] = np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((160, 160), Image.BILINEAR))
    return out


def build_trunk(workers: int = 8, chunk: int = 512) -> None:
    """Trunk activations of every dumped face row (slot = rows_table row); parity vs the cached facenet embedding."""
    import subprocess

    rt = D.rows_table("face")
    faces = Faces()
    has = faces.has(np.arange(len(rt)))
    n = int(np.flatnonzero(has).max()) + 1 if has.any() else 0
    if not has[:n].all():
        raise RuntimeError(f"{(~has[:n]).sum()} rows below {n} have no JPEG; run tv1.dump_faces first")
    rt = rt.iloc[:n]
    tmp = TRUNK.with_suffix(".tmp")
    mm = np.memmap(tmp, np.float16, "w+", shape=(n, *SHAPE))
    emb = np.zeros((n, 512), np.float16)
    net = FaceNet().to(DEV)
    t0 = time.time()
    starts = list(range(0, n, chunk))
    with mp.get_context("spawn").Pool(workers) as pool:
        # bounded window of pending chunks (Pool.imap would read every JPEG into RAM up front)
        pending: list = []
        nxt, a = 0, 0
        while a < n:
            while nxt < len(starts) and len(pending) < 2 * workers:
                s = starts[nxt]
                pending.append(pool.apply_async(_prep, ([faces.jpeg(r) for r in range(s, min(s + chunk, n))],)))
                nxt += 1
            img = pending.pop(0).get()
            with torch.no_grad():
                h = net.trunk(torch.as_tensor(img, device=DEV))
                emb[a : a + len(img)] = net.tail(h).cpu().numpy()
            mm[a : a + len(img)] = h.cpu().numpy().astype(np.float16)
            a += len(img)
            if (a // chunk) % 200 == 0 or a == n:
                el = time.time() - t0
                print(f"{a}/{n} {a / el:.0f}/s eta {(n - a) / (a / el) / 60:.1f} min", flush=True)
    mm.flush()
    del mm
    cos = np.zeros(n, np.float32)
    for src, sub in rt.groupby("source", sort=False):
        i = sub.index.to_numpy()
        cos[i] = (D.gather(src, ENC, sub.sha1.to_numpy()) * emb[i].astype(np.float32)).sum(1)
    idx = pd.DataFrame({"slot": np.arange(n), "source": rt.source.to_numpy(), "sha1": rt.sha1.to_numpy(), "cos": cos})
    per = idx.groupby("source").cos.agg(["count", "mean", "min", lambda c: float(np.quantile(c, 0.01))])
    print(per.to_string(), flush=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=D.REPO).stdout.strip()
    vr = D.rows_table("voice")
    meta = {"rows": n, "voxblink2_face": int((rt.source == "voxblink2").sum()),
            "voxblink2_voice": int((vr.source == "voxblink2").sum()), "shape": list(SHAPE), "dtype": "float16",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": git,
            "parity_cos_mean": float(cos.mean()), "parity_cos_min": float(cos.min())}
    idx.to_parquet(TRUNK_INDEX, index=False)
    tmp.rename(TRUNK)
    TRUNK_META.write_text(json.dumps(meta, indent=1))
    print(f"TRUNK DONE {meta}", flush=True)


def load_trunk() -> tuple[np.memmap, dict]:
    meta = json.loads(TRUNK_META.read_text())
    return np.memmap(TRUNK, np.float16, "r", shape=(meta["rows"], *SHAPE)), meta


def dev_trunk(sha1: np.ndarray, net: FaceNet) -> np.ndarray:
    """Trunk activations of dev faces (raw image -> r224 -> JPEG q95 -> 160, as the training rows); cached."""
    from tailor.media import face_prep, load_image_file

    if DEV_TRUNK.exists():
        z = np.load(DEV_TRUNK)
        have = pd.Index(z["sha1"])
        if set(sha1) <= set(have):
            return z["h"][have.get_indexer(sha1)]
    man = pd.read_parquet(D.FEAT / "challenge" / "manifest.parquet")
    man = man[man.modality == "face"].drop_duplicates("sha1").set_index("sha1")
    h = np.zeros((len(sha1), *SHAPE), np.float16)
    for a in range(0, len(sha1), 256):
        img = _prep([encode(face_prep(load_image_file(man.ref[s]))["r224"]) for s in sha1[a : a + 256]])
        h[a : a + 256] = net.trunk(torch.as_tensor(img, device=DEV)).cpu().numpy()
    np.savez(DEV_TRUNK, sha1=np.asarray(sha1, dtype=str), h=h)
    return h


def slice_of(encoders: list[str]) -> tuple[int, int, int]:
    emb = [e for e in encoders if e not in D.ATTR]
    start = 0
    for e in emb:
        d = D.cache_emb("challenge", e).shape[1]
        if e == ENC:
            return start, start + d, len(emb)
        start += d
    raise KeyError(ENC)


@torch.no_grad()
def embed(net: FaceNet, h: np.ndarray, batch: int = 4096) -> np.ndarray:
    return np.concatenate([net.tail(torch.as_tensor(h[a : a + batch], device=DEV)).cpu().numpy()
                           for a in range(0, len(h), batch)]) if len(h) else np.zeros((0, 512), np.float32)


class FTX:
    """Array-like face input: cached bank rows with the facenet slice recomputed by the (fine-tuned) tail."""

    def __init__(self, base, trunk: np.memmap, net: FaceNet, sl, chunk: int = 16384):
        self.base, self.trunk, self.net, self.sl, self.chunk = base, trunk, net, sl, chunk
        self.shape = base.shape

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, rows) -> np.ndarray:
        rows = np.arange(len(self))[rows] if isinstance(rows, slice) else np.asarray(rows)
        x = np.asarray(self.base[rows], np.float32)
        a, b, k = self.sl
        for i in range(0, len(rows), self.chunk):
            r = rows[i : i + self.chunk]
            o = np.argsort(r)
            h = np.empty((len(r), *SHAPE), np.float16)
            h[o] = self.trunk[r[o]]
            x[i : i + self.chunk, a:b] = embed(self.net, h) / math.sqrt(k)
        return x


def fit(cfg: dict, fbank, vbank, held: set[str], trunk: np.memmap, seed: int, log=print):
    tcfg, mcfg, fcfg = cfg["train"], cfg["model"], cfg["ft"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fr, vr = fbank.rows.reset_index(drop=True), vbank.rows.reset_index(drop=True)
    excl = set(tcfg.get("exclude", []))
    use_aug = tcfg.get("aug", True)
    fkeep = ~fr.identity.isin(held).to_numpy() & (use_aug | ~fr.aug.to_numpy()) & ~fr.source.map(group).isin(excl).to_numpy()
    vkeep = ~vr.identity.isin(held).to_numpy() & (use_aug | ~vr.aug.to_numpy()) & ~vr.source.map(group).isin(excl).to_numpy()
    fkeep &= np.arange(len(fr)) < len(trunk)
    id_index = pd.Index(sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep])))
    w = identity_weights(vr[vkeep], id_index, tcfg)
    batch, steps = min(tcfg.get("batch", 512), int((w > 0).sum())), tcfg.get("steps", 4000)
    warm = tcfg.get("warmup", 200)
    warm = int(warm * steps) if warm < 1 else int(warm)
    vs = Sampler(vr, vbank.x, id_index, vkeep)
    frows = np.flatnonzero(fkeep)
    fcls = id_index.get_indexer(fr.identity.to_numpy()[frows])
    frows, fcls = frows[fcls >= 0], fcls[fcls >= 0]
    o = np.argsort(fcls, kind="stable")
    frows, fcls = frows[o], fcls[o]
    fcount = np.bincount(fcls, minlength=len(id_index))
    fstart = np.concatenate([[0], np.cumsum(fcount)[:-1]])

    centers = (None, None)
    if mcfg.get("center", True):
        centers = (make_center(cfg["face"], fbank, fkeep), make_center(cfg["voice"], vbank, vkeep))
    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(id_index), {**mcfg, "w_cls": 0.0}, centers).to(DEV)
    net = FaceNet(fcfg.get("train", "none")).to(DEV)
    if fcfg.get("init"):
        ck = torch.load(Path(D.REPO / fcfg["init"]) / "models" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
        if list(ck["id_index"]) != list(id_index):
            raise ValueError("init run trained on other identities")
        model.load_state_dict(ck["state"])
        net.m.load_state_dict(ck["tail"], strict=False)
    head0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    tail0 = net.tail_state()
    train_tail = fcfg.get("train", "none") != "none"
    lr_ft = float(fcfg.get("lr", 1e-5))  # --set ft.lr=1e-5 arrives as a string (YAML 1.1)
    head_lr = float(fcfg.get("head_lr", tcfg.get("lr", 1e-3)))
    groups = [{"params": model.parameters(), "lr": head_lr, "weight_decay": tcfg.get("wd", 1e-4)}]
    p0 = []
    if train_tail:
        groups.append({"params": net.trainable(), "lr": lr_ft, "weight_decay": float(fcfg.get("wd", 0.0))})
        p0 = [p.detach().clone() for p in net.trainable()]
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, max(1, warm)))
    tau = mcfg.get("tau", 0.07)
    l2sp, distill = float(fcfg.get("l2sp", 0.0)), float(fcfg.get("distill", 0.0))
    ref = None
    if distill > 0:
        ref = FaceNet().to(DEV)
        ref.requires_grad_(False)
    a, b, k = slice_of(cfg["face"])

    q: queue.Queue = queue.Queue(maxsize=8)

    def loader():
        for _ in range(steps):
            y = rng.choice(len(id_index), size=batch, replace=False, p=w)
            r = frows[fstart[y] + (rng.random(batch) * fcount[y]).astype(np.int64)]
            o = np.argsort(r)
            base = np.empty((batch, fbank.x.shape[1]), np.float32)
            base[o] = fbank.x[r[o]]
            h = np.empty((batch, *SHAPE), np.float16)
            h[o] = trunk[r[o]]
            q.put((y, torch.from_numpy(base).pin_memory(), torch.from_numpy(h).pin_memory()))

    th = threading.Thread(target=loader, daemon=True)
    th.start()
    model.train()
    t0, waited = time.time(), 0.0
    for step in range(steps):
        tw = time.time()
        y, base, h = q.get()
        waited += time.time() - tw
        yt = torch.as_tensor(y, device=DEV)
        xf, h = base.to(DEV, non_blocking=True), h.to(DEV, non_blocking=True)
        if train_tail:
            z = net.tail(h)
        else:
            with torch.no_grad():
                z = net.tail(h)
        xf = torch.cat([xf[:, :a], z / math.sqrt(k), xf[:, b:]], 1)
        f, v = model.face(xf), model.voice(vs.draw(yt))
        loss = masked_supcon(f, v, yt, tau)
        reg = torch.zeros((), device=DEV)
        if l2sp > 0:
            reg = reg + l2sp * sum(((p - q0) ** 2).sum() for p, q0 in zip(net.trainable(), p0, strict=True))
        if ref is not None:
            with torch.no_grad():
                z0 = ref.tail(h)
            reg = reg + distill * (1 - (z * z0).sum(1)).mean()
        opt.zero_grad(set_to_none=True)
        (loss + reg).backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, steps // 4) == 0:
            el = time.time() - t0
            drift = 0.0
            if train_tail:
                drift = math.sqrt(sum(float(((p - q0) ** 2).sum()) for p, q0 in zip(net.trainable(), p0, strict=True)))
            log(f"  seed {seed} step {step + 1}/{steps} loss={float(loss):.3f} reg={float(reg):.4f} |dtheta|={drift:.3f} "
                f"({el:.0f}s, loader wait {waited:.0f}s, gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)")
    model.eval()
    return model, net, id_index, head0, tail0


def interpolate(model, net: FaceNet, head0: dict, tail0: dict, alpha: float):
    """WiSE-FT: copies with theta_0 + alpha (theta - theta_0) for the head and the tail."""
    if alpha == 1.0:
        return model, net
    m2, n2 = copy.deepcopy(model), copy.deepcopy(net)
    hs = model.state_dict()
    m2.load_state_dict({k: (head0[k] + alpha * (v - head0[k])) if v.is_floating_point() else v for k, v in hs.items()})
    ts = net.tail_state()
    n2.m.load_state_dict({k: (tail0[k] + alpha * (v - tail0[k])) if v.is_floating_point() else v for k, v in ts.items()},
                         strict=False)
    return m2, n2


def sims(cfg, model, net, id_index, fbank, vbank, trunk, held, trials, pairs, dev_h):
    sl = slice_of(cfg["face"])
    ftbank = D.Bank(FTX(fbank.x, trunk, net, sl), fbank.rows)
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    ff = np.zeros((len(fbank.x), model.face.net[-1].out_features), np.float32)
    vv = np.zeros((len(vbank.x), model.voice.net[-1].out_features), np.float32)
    ff[fi] = project(model.face, ftbank.x[fi])
    vv[vi] = project(model.voice, vbank.x[vi])
    scoring = S.Scorer(cfg.get("score", {}), model, ftbank, vbank, id_index, held)
    cv = scoring.cv(ff[trials.face], vv[trials.voice], trials)
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dfx = D.dev_features("face", tuple(cfg["face"]), fu)
    a, b, k = sl
    dfx[:, a:b] = embed(net, dev_h) / math.sqrt(k)
    dev = scoring.dev(pairs, pd.Index(fu), project(model.face, dfx), pd.Index(vu),
                      project(model.voice, D.dev_features("voice", tuple(cfg["voice"]), vu)))
    return np.asarray(cv, np.float64), dev.to_numpy(np.float64)


def run(cfg: dict, log=print, estimate: bool = True) -> list[dict]:
    trunk, meta = load_trunk()
    with snapshot({"voxblink2": {"face": meta["voxblink2_face"], "voice": meta["voxblink2_voice"]}}):
        return _run(cfg, trunk, meta, log, estimate)


def _run(cfg: dict, trunk, meta, log=print, estimate: bool = True) -> list[dict]:
    t0 = time.time()
    name = cfg["name"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / f"{stamp}_{name}"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    fe, ve = tuple(cfg["face"]), tuple(cfg["voice"])
    fbank, vbank = D.bank("face", fe), D.bank("voice", ve)
    if len(fbank.x) != meta["rows"]:
        raise RuntimeError(f"face bank {len(fbank.x)} rows != trunk {meta['rows']}")
    held = SP.holdout_ids(cfg.get("split_seed", 0))
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    train_held = held if cfg.get("holdout", True) else set()
    pairs = D.dev_pairs()
    dev_h = dev_trunk(pairs.face_sha1.unique(), FaceNet().to(DEV))
    seeds = [cfg.get("seed", 0) + k for k in range(cfg.get("seeds", 1))]
    alphas = [float(x) for x in cfg["ft"].get("wise", [1.0])]
    if any(x != 1.0 for x in alphas) and not cfg["ft"].get("init"):
        raise ValueError("wise < 1 needs ft.init (theta_0 must be a trained head)")
    log(f"[{name}] FT {ENC} {cfg['ft']}; face {fe} {fbank.x.shape}, voice {ve} {vbank.x.shape}, seeds {seeds}")
    acc = {x: ([], []) for x in alphas}
    for s in seeds:
        model, net, id_index, head0, tail0 = fit(cfg, fbank, vbank, train_held, trunk, s, log)
        torch.save({"state": model.state_dict(), "tail": net.tail_state(), "cfg": cfg, "seed": s,
                    "id_index": list(id_index)}, out / "models" / f"seed{s}.pt")
        for x in alphas:
            m2, n2 = interpolate(model, net, head0, tail0, x)
            c, d = sims(cfg, m2, n2, id_index, fbank, vbank, trunk, held, trials, pairs, dev_h)
            acc[x][0].append(c)
            acc[x][1].append(d)
        del model, net
        torch.cuda.empty_cache()
    results = []
    for x in alphas:
        tag = name if x == 1.0 else f"{name}_a{x:g}"
        cv_all, dev_all = acc[x]
        cv_sim, dev_sim = np.mean(cv_all, 0), np.mean(dev_all, 0)
        np.save(out / f"cv_sim_{tag}.npy", cv_sim.astype(np.float32))
        res = {"cv": cv_from_scores(cv_sim, trials), "cv_valid": bool(cfg.get("holdout", True)),
               "cv_seeds": [cv_from_scores(c, trials)["cv_overall"] for c in cv_all], "alpha": x}
        pairs.assign(sim=dev_sim)[["pair_id", "track", "lang", "sim"]].to_parquet(out / f"dev_sim_{tag}.parquet")
        if x == 1.0:  # the names tv2.family reads
            np.save(out / "cv_sim.npy", cv_sim.astype(np.float32))
            pairs.assign(sim=dev_sim)[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")
        if estimate:
            zp = E.write_dev_zip(pd.Series(dev_sim, index=pairs.index), pairs, out / f"{tag}.zip")
            res["est"] = E.estimate(zp)
            res["zip"] = str(zp.relative_to(D.REPO))
        res["minutes"] = (time.time() - t0) / 60
        append_row(stamp, tag, {**cfg, "ft": {**cfg["ft"], "alpha": x}}, res)
        log(summary(tag, res) + f"  CV per seed {[round(v, 2) for v in res['cv_seeds']]}")
        results.append(res)
    (out / "result.json").write_text(json.dumps(results, indent=1))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("trunk")
    t.add_argument("--workers", type=int, default=8)
    r = sp.add_parser("run")
    r.add_argument("config")
    r.add_argument("--set", nargs="*", default=[])
    r.add_argument("--name")
    r.add_argument("--no-est", action="store_true")
    a = ap.parse_args()
    if a.cmd == "trunk":
        build_trunk(a.workers)
        return
    cfg = copy.deepcopy(yaml.safe_load(Path(a.config).read_text()))
    for kv in a.set:
        kk, v = kv.split("=", 1)
        set_key(cfg, kk, v)
    if a.name:
        cfg["name"] = a.name
    run(cfg, estimate=not a.no_est)


if __name__ == "__main__":
    main()
