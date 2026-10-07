"""Tailor-pack cross-modal heads (GPU or CPU). Inductive: dev pairs are scored one by one with fixed weights.

Data: flat pack from pack.py (FLAG train + external identities incl. VoxCeleb2-dev). Every encoder block is
L2-normalised, centred with FLAG-train statistics, re-normalised (same as heads.py). A source without an
encoder gets a zero block. Dev inputs are only forward-passed at the end; no dev statistics anywhere.

Outputs per config: <out>/<tag>.npz (one similarity array per dev list, official order), metrics in
<out>/metrics.jsonl (held-out vox1test cross-modal EER as a label-free-on-dev sanity check).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

LISTS = ["no_gender_English", "no_gender_Bangla", "gender_English", "gender_Bangla"]
VOX2DEV = [f"vox2dev_{i}" for i in range(1, 7)]
ATTR = {"fage": "mivolo_v2", "vage": "audeering_age_gender", "lidp": "commonlanguage_lid_probs"}   # attribute inputs (age, gender probs)
WIN = {"wes", "ecapa"}   # voice encoders with window embeddings in nsub20-tailor-win
ALIAS = {**ATTR, "ada": "adaface_ir101", "r50": "arcface_r50", "lid": "commonlanguage_lid", "fnet": "facenet", "senet": "senet50_vggface2", "r100": "arcface_r100", "vgg": "vggfc7",
         "wes": "wespeaker_r293", "w34": "wespeaker_r34", "ecapa": "ecapa_sb", "eorg": "ecapa_org"}


@dataclass
class Cfg:
    face: tuple = ("fnet",)
    voice: tuple = ("wes", "ecapa")
    src: dict = field(default_factory=lambda: {"challenge": 1.0})   # source -> share of each epoch
    natural: bool = False           # True: sample pairs uniformly (shares ignored), like heads.py
    epoch_size: int = 0             # pairs per epoch (0 = size of all selected sources)
    dim: int = 256
    hidden: int = 1024
    dropout: float = 0.6
    in_drop: float = 0.5
    temp: float = 0.2
    epochs: int = 15
    bs: int = 512
    lr: float = 1e-3
    wd: float = 1e-4
    gender_adv: float = 0.0
    gender_batches: float = 0.0     # fraction of batches drawn from one (pseudo-)gender only
    wg: float = 0.0                 # weight of a within-gender supcon term (cross-gender negatives masked)
    attr_w: float = 0.5             # block norm of z-scored attribute inputs (fage / vage)
    hard_batches: float = 0.0       # fraction of batches built from neighbouring same-gender identities
    hard_ids: int = 64              # identities per hard batch (bs // hard_ids pairs each)
    win_p: float = 0.0              # prob. of replacing a training voice by one of its 3 s window embeddings
    seed: int = 0
    seed0: int = 0                  # first seed (re-runs with new seeds for ensemble diversity)
    hard_age: float = 0.0           # hard-batch neighbours: minus hard_age * |age gap| / 10 years in the similarity
    clean_ids: tuple = ()           # external sources to clean: drop identities whose within-identity median cosine
                                    # (arcface_r100 faces or wespeaker_r293 voices) is below that source's
                                    # between-identity 95th percentile (label-free rule, voxblink2 quality report)
    repair_p: float = 0.0           # prob. of pairing a training face with a random voice of the same identity
    mu_all: bool = False            # centre inputs on all training sources (share-weighted), not FLAG train only
    ema: float = 0.0                # EMA decay of weights used for scoring (0 = off)
    proto_w: float = 0.0            # weight of an AM-softmax identity loss on both embeddings
    proto_m: float = 0.2            # AM-softmax margin
    tag: str = ""


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class Pack:
    """Lazy loader of the flat pack; caches unique-row embedding blocks per (source, encoder)."""

    def __init__(self, root: Path):
        roots = [Path(r) for r in (root if isinstance(root, (list, tuple)) else [root])]
        self.root = roots[0]
        self.cache = {}
        # files may sit in sub-folders (Kaggle extracts one zip per source): index by file name
        self.files = {p.name: p for r in roots for p in r.rglob("*") if p.is_file()}

    def path(self, name):
        return self.files.get(name, self.root / name)

    def pairs(self, src):
        return pd.read_parquet(self.path(f"{src}__pairs.parquet"))

    def block(self, src, enc):
        key = (src, enc)
        if key not in self.cache:
            e = self.path(f"{src}__{enc}__emb.npy")
            if not e.exists():
                self.cache[key] = None
            else:
                i = pd.read_parquet(self.path(f"{src}__{enc}__idx.parquet"))
                x = np.load(e).astype(np.float32)
                if x.shape[1] > 8:  # identity embeddings; attributes stay raw
                    x = l2n(x).astype(np.float16)
                self.cache[key] = (dict(zip(i.sha1, i.emb_row)), x)
        return self.cache[key]

    def win(self, src, enc):
        e = self.path(f"{src}__{enc}__win.npy")
        if not e.exists():
            return None
        sha = pd.read_parquet(self.path(f"{src}__{enc}__winsha.parquet")).sha1.values
        return sha, np.load(e)

    def gather(self, src, enc, sha1s):
        b = self.block(src, enc)
        if b is None:
            return None
        row = pd.Series(sha1s).map(b[0])
        out = np.full((len(sha1s), b[1].shape[1]), np.nan, np.float32)
        ok = row.notna().values
        out[ok] = b[1][row[ok].astype(int).values].astype(np.float32)
        return out


def expand(src: dict) -> dict:
    out = {}
    for s, w in src.items():
        if s == "vox2dev":
            for v in VOX2DEV:
                out[v] = w / len(VOX2DEV)
        else:
            out[s] = w
    return out


class Data:
    def __init__(self, cfg: Cfg, pack: Pack):
        self.cfg, self.pack = cfg, pack
        srcs = expand(cfg.src)
        tr = pack.pairs("challenge")
        g = pd.read_parquet(pack.path("train__gender.parquet"))
        tr = tr.merge(g, on="identity", how="left")
        # normalisation statistics from FLAG train pairs only
        self.mu = {}
        for e in cfg.face:
            self.mu[e] = self.fit_mu(e, pack.gather("challenge", ALIAS[e], tr.face_sha1.values))
        for e in cfg.voice:
            self.mu[e] = self.fit_mu(e, pack.gather("challenge", ALIAS[e], tr.voice_sha1.values))
        self.pairs_of = {}
        for s in srcs:
            p = tr if s == "challenge" else pack.pairs(s)
            if s.split("_")[0] in cfg.clean_ids or s in cfg.clean_ids:
                p = self.clean(s, p)
            self.pairs_of[s] = p
        if cfg.mu_all:  # share-weighted mean over all training sources (identity encoders only)
            rng = np.random.default_rng(0)
            for m, encs in (("f", cfg.face), ("v", cfg.voice)):
                for e in encs:
                    if e in ATTR:
                        continue
                    acc, wsum = 0.0, 0.0
                    for s, w in srcs.items():
                        p = self.pairs_of[s]
                        q = p.iloc[rng.choice(len(p), min(20000, len(p)), replace=False)]
                        x = pack.gather(s, ALIAS[e], (q.face_sha1 if m == "f" else q.voice_sha1).values)
                        if x is None:
                            continue
                        x = l2n(np.nan_to_num(x))
                        acc = acc + w * x.mean(0, keepdims=True)
                        wsum += w
                    self.mu[e] = acc / wsum
        # per encoder: one matrix of unique normalised rows over all sources (+ a zero row) and per-pair indices
        self.U = {("f", e): [] for e in cfg.face}
        self.U.update({("v", e): [] for e in cfg.voice})
        self.I = {k: [] for k in self.U}
        base = {k: 0 for k in self.U}
        wk = [k for k in self.U if k[0] == "v" and k[1] in WIN] if cfg.win_p > 0 else []
        self.W = {k: [] for k in wk}
        self.WS = {k: [] for k in wk}
        self.WC = {k: [] for k in wk}
        wbase = {k: 0 for k in wk}
        ids, gen, sw, ages = [], [], [], []
        for s, w in srcs.items():
            p = self.pairs_of[s]
            for (m, e) in self.U:
                sha = (p.face_sha1 if m == "f" else p.voice_sha1).values
                b = pack.block(s, ALIAS[e])
                if b is None:
                    self.I[(m, e)].append(np.full(len(p), -1, np.int64))
                    continue
                x = b[1].astype(np.float32)
                self.U[(m, e)].append(self.prep(e, x).astype(np.float16))
                r = pd.Series(sha).map(b[0])
                self.I[(m, e)].append(np.where(r.notna(), r.fillna(0).astype(np.int64) + base[(m, e)], -1))
                base[(m, e)] += len(x)
                if (m, e) in self.W:
                    self.add_windows((m, e), s, b, len(x), wbase)
            ids.append((s.split("_")[0] + ":" + p.identity.astype(str)).values)
            gen.append(self.gender(s, p))
            ages.append(self.age_of(s, p))
            sw.append(np.full(len(p), 1.0 if cfg.natural else w / len(p)))
            print(f"  data {s}: {len(p)} pairs, {p.identity.nunique()} ids, share {w:.3f}", flush=True)
        for k in self.U:  # zero row at the end for missing encoder / file
            dim = self.mu[k[1]].shape[1]
            self.U[k] = np.concatenate(self.U[k] + [np.zeros((1, dim), np.float16)])
            i = np.concatenate(self.I[k])
            self.I[k] = np.where(i < 0, len(self.U[k]) - 1, i)
        for k in self.W:  # aligned with U rows (last = zero row, no windows)
            dim = self.mu[k[1]].shape[1]
            self.W[k] = np.concatenate(self.W[k] + [np.zeros((1, dim), np.float16)])
            self.WS[k] = np.concatenate(self.WS[k] + [np.zeros(1, np.int64)])
            self.WC[k] = np.concatenate(self.WC[k] + [np.zeros(1, np.int64)])
            print(f"  windows {k[1]}: {len(self.W[k])} rows, {int((self.WC[k] > 1).sum())} clips with >1 window", flush=True)
        _, self.y = np.unique(np.concatenate(ids), return_inverse=True)
        self.g = np.concatenate(gen)
        self.age = np.concatenate(ages).astype(np.float32)
        self.p = np.concatenate(sw)
        self.p /= self.p.sum()
        self.epoch_size = cfg.epoch_size or len(self.y)
        self.dims = (sum(self.mu[e].shape[1] for e in cfg.face), sum(self.mu[e].shape[1] for e in cfg.voice))

    def add_windows(self, k, src, b, n_rows, wbase):
        w = self.pack.win(src, ALIAS[k[1]])
        ws, wc = np.zeros(n_rows, np.int64), np.zeros(n_rows, np.int64)
        if w is not None:
            wsha, wemb = w
            o = np.argsort(wsha, kind="stable")
            wsha = wsha[o]
            uniq, st, ct = np.unique(wsha, return_index=True, return_counts=True)
            self.W[k].append(self.prep(k[1], wemb[o].astype(np.float32)).astype(np.float16))
            row_sha = np.empty(n_rows, object)
            for sh, r in b[0].items():
                row_sha[r] = sh
            pos = np.clip(np.searchsorted(uniq, row_sha.astype(str)), 0, len(uniq) - 1)
            hit = uniq[pos] == row_sha.astype(str)
            ws[hit] = st[pos[hit]] + wbase[k]
            wc[hit] = ct[pos[hit]]
            wbase[k] += len(wsha)
        self.WS[k].append(ws)
        self.WC[k].append(wc)

    def fit_mu(self, e, x):
        if e in ATTR:
            return np.stack([np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6])
        return np.nanmean(x, 0, keepdims=True)

    def prep(self, e, x):
        if e in ATTR:
            z = np.clip((x - self.mu[e][0]) / self.mu[e][1], -4, 4)
            return np.nan_to_num(z) * self.cfg.attr_w / np.sqrt(x.shape[1])
        return l2n(x - self.mu[e])

    def feats(self, src, sha1s, encs):
        out = []
        for e in encs:
            x = self.pack.gather(src, ALIAS[e], sha1s)
            if x is None:  # encoder missing for this source: zero block
                out.append(np.zeros((len(sha1s), self.mu[e].shape[1]), np.float16))
                continue
            bad = np.isnan(x[:, 0])
            x[bad] = 0.0
            x = self.prep(e, x)
            x[bad] = 0.0
            out.append(x.astype(np.float16))
        return np.concatenate(out, 1)

    def gender(self, src, p):
        """1 = female, 0 = male, -1 unknown. FLAG train: metadata. Others: face (mivolo) + voice (audeering) agree."""
        if "gender" in p:
            return (p.gender.values == "f").astype(np.int64)
        f = self.pack.gather(src, "mivolo_v2", p.face_sha1.values)
        v = self.pack.gather(src, "audeering_age_gender", p.voice_sha1.values)
        if f is None or v is None:
            return -np.ones(len(p), np.int64)
        pm = (f[:, 1] + v[:, 2]) / 2
        g = np.where(pm > 0.8, 0, np.where(pm < 0.2, 1, -1))
        g[np.isnan(pm)] = -1
        return g.astype(np.int64)

    def clean(self, src, p, n_between=20000):
        """Drop identities whose within-identity median cosine is below the source's between-identity p95,
        in faces (arcface_r100) or voices (wespeaker_r293). Uses training-source embeddings only."""
        rng = np.random.default_rng(0)
        bad = set()
        for enc, col in (("arcface_r100", "face_sha1"), ("wespeaker_r293", "voice_sha1")):
            x = self.pack.gather(src, enc, p[col].values)
            if x is None:
                continue
            x = l2n(np.nan_to_num(x))
            ids = p.identity.values
            i, j = rng.integers(0, len(p), n_between), rng.integers(0, len(p), n_between)
            m = ids[i] != ids[j]
            thr = np.percentile((x[i[m]] * x[j[m]]).sum(1), 95)
            for ident, idx in pd.Series(np.arange(len(p))).groupby(ids).indices.items():
                if len(idx) < 2:
                    continue
                v = x[idx]
                c = v @ v.T
                med = np.median(c[np.triu_indices(len(idx), 1)])
                if med < thr:
                    bad.add(ident)
        print(f"  clean {src}: drop {len(bad)} of {p.identity.nunique()} identities", flush=True)
        return p[~p.identity.isin(bad)].reset_index(drop=True)

    def age_of(self, src, p):
        """Mean of face (MiVOLO) and voice (audeering) age estimates in years; NaN when missing."""
        f = self.pack.gather(src, "mivolo_v2", p.face_sha1.values)
        v = self.pack.gather(src, "audeering_age_gender", p.voice_sha1.values)
        a = [x[:, 0] for x in (f, v) if x is not None]
        if not a:
            return np.full(len(p), np.nan, np.float32)
        with np.errstate(all="ignore"):
            return np.nanmean(np.stack(a), 0)

    def dev_windows(self):
        """Per dev list: (face feats, window-level voice feats, pair index of each window row).
        Voice encoders with window embeddings use their 3 s windows; other voice inputs repeat the clip row.
        Only the pair's own clip is used (no other dev pair is involved)."""
        d = self.pack.pairs("dev")
        win = {}
        for e in self.cfg.voice:
            if e in WIN:
                w = self.pack.win("challenge", ALIAS[e])
                if w is not None:
                    o = np.argsort(w[0], kind="stable")
                    sha = w[0][o]
                    uniq, st, ct = np.unique(sha, return_index=True, return_counts=True)
                    win[e] = (dict(zip(uniq, zip(st, ct))), w[1][o])
        if not win:
            return None
        out = {}
        for name in LISTS:
            q = d[d.list == name]
            f = self.feats("challenge", q.face_sha1.values, self.cfg.face).astype(np.float32)
            clip = {e: self.feats("challenge", q.voice_sha1.values, (e,)).astype(np.float32) for e in self.cfg.voice}
            ref = next(iter(win))
            pid, rows = [], []
            for i, sh in enumerate(q.voice_sha1.values):
                st, ct = win[ref][0].get(sh, (0, 0))
                n = max(1, ct)
                pid += [i] * n
                rows.append((st, ct))
            blocks = []
            for e in self.cfg.voice:
                if e in win:
                    parts = []
                    for i, (st, ct) in enumerate(rows):
                        parts.append(win[e][1][st:st + ct].astype(np.float32) if ct else None)
                    x = []
                    for i, pt in enumerate(parts):
                        x.append(self.prep(e, pt) if pt is not None else clip[e][i:i + 1])
                    blocks.append(np.concatenate(x).astype(np.float32))
                else:
                    blocks.append(np.repeat(clip[e], [max(1, ct) for _, ct in rows], 0))
            out[name] = (f, np.concatenate(blocks, 1), np.array(pid))
        return out

    def dev(self):
        d = self.pack.pairs("dev")
        out = {}
        for name in LISTS:
            q = d[d.list == name]
            out[name] = (self.feats("challenge", q.face_sha1.values, self.cfg.face).astype(np.float32),
                         self.feats("challenge", q.voice_sha1.values, self.cfg.voice).astype(np.float32))
        return out

    def heldout(self, src="vox1test", n_neg=4, seed=0):
        """Cross-modal trials on a held-out source: positives = same clip, negatives = other identity, same gender."""
        p = self.pack.pairs(src)
        if src in expand(self.cfg.src):
            return None
        rng = np.random.default_rng(seed)
        g = self.gender(src, p)
        f = self.feats(src, p.face_sha1.values, self.cfg.face).astype(np.float32)
        v = self.feats(src, p.voice_sha1.values, self.cfg.voice).astype(np.float32)
        ids = p.identity.values
        fi, vi, lab = list(range(len(p))), list(range(len(p))), [1] * len(p)
        for i in range(len(p)):
            cand = np.nonzero((ids != ids[i]) & (g == g[i]))[0]
            for j in rng.choice(cand, size=min(n_neg, len(cand)), replace=False):
                fi.append(j); vi.append(i); lab.append(0)
        return f[fi], v[vi], np.array(lab)


def branch(i, cfg):
    if cfg.hidden:
        return nn.Sequential(nn.Dropout(cfg.in_drop), nn.Linear(i, cfg.hidden), nn.BatchNorm1d(cfg.hidden), nn.GELU(),
                             nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, cfg.dim))
    return nn.Sequential(nn.Dropout(cfg.in_drop), nn.Linear(i, cfg.dim))


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


class Head(nn.Module):
    def __init__(self, df, dv, cfg, n_id=0):
        super().__init__()
        self.f, self.v = branch(df, cfg), branch(dv, cfg)
        self.adv = nn.Linear(cfg.dim, 2)
        self.proto = nn.Parameter(torch.randn(n_id, cfg.dim) * 0.01) if cfg.proto_w > 0 else None

    def forward(self, xf, xv):
        return F.normalize(self.f(xf), dim=1), F.normalize(self.v(xv), dim=1)


def supcon(zf, zv, y, t, mask=None):
    sim = zf @ zv.t() / t
    if mask is not None:  # drop masked negatives (e.g. other-gender pairs)
        sim = sim.masked_fill(mask, -1e4)
    pos = (y[:, None] == y[None, :]).float()
    lf = -(F.log_softmax(sim, 1) * pos).sum(1) / pos.sum(1)
    lv = -(F.log_softmax(sim.t(), 1) * pos).sum(1) / pos.sum(1)
    return (lf.mean() + lv.mean()) / 2


def train(cfg: Cfg, data: Data, dev_t):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    U = {k: torch.tensor(v, device=dev_t) for k, v in data.U.items()}
    I = {k: torch.tensor(v, device=dev_t) for k, v in data.I.items()}
    y = torch.tensor(data.y, device=dev_t)
    g = torch.tensor(data.g, device=dev_t)
    p = torch.tensor(data.p, dtype=torch.float64)
    fk = [("f", e) for e in cfg.face]
    vk = [("v", e) for e in cfg.voice]

    def xf(b):
        return torch.cat([U[k][I[k][b]] for k in fk], 1).float()

    W = {k: torch.tensor(v, device=dev_t) for k, v in data.W.items()}
    WS = {k: torch.tensor(v, device=dev_t) for k, v in data.WS.items()}
    WC = {k: torch.tensor(v, device=dev_t) for k, v in data.WC.items()}

    def xv(b):
        if not W or not model.training:
            return torch.cat([U[k][I[k][b]] for k in vk], 1).float()
        u = torch.rand(len(b), device=dev_t)
        use = torch.rand(len(b), device=dev_t) < cfg.win_p
        out = []
        for k in vk:
            r = I[k][b]
            x = U[k][r]
            if k in W:
                c = WC[k][r]
                j = WS[k][r] + (u * c).long().clamp(max=(c - 1).clamp(min=0))
                m = use & (c > 0)
                x = torch.where(m[:, None], W[k][j], x)
            out.append(x)
        return torch.cat(out, 1).float()

    # hard batches: identity centroids (first face + first voice block), same-gender nearest identities
    n_id = int(y.max()) + 1
    order = torch.argsort(y)                       # pairs grouped by identity (hard batches, re-pairing)
    cnt = torch.bincount(y, minlength=n_id)
    start = torch.cumsum(cnt, 0) - cnt
    if cfg.hard_batches > 0:
        def centroid(k):
            x = U[k][I[k]].float()
            c = torch.zeros(n_id, x.shape[1], device=dev_t).index_add_(0, y, x)
            return F.normalize(c, dim=1)
        sim = centroid(fk[0]) @ centroid(fk[0]).t() + centroid(vk[0]) @ centroid(vk[0]).t()
        if cfg.hard_age > 0:
            a = torch.tensor(np.nan_to_num(data.age), device=dev_t)
            ok = torch.tensor(~np.isnan(data.age), device=dev_t).float()
            ia = torch.zeros(n_id, device=dev_t).index_add_(0, y, a) /                 torch.zeros(n_id, device=dev_t).index_add_(0, y, ok).clamp(min=1)
            sim = sim - cfg.hard_age * (ia[:, None] - ia[None, :]).abs() / 10
        gs = torch.zeros(n_id, device=dev_t).index_add_(0, y, (g == 1).float())
        gn = torch.zeros(n_id, device=dev_t).index_add_(0, y, (g >= 0).float())
        gid = torch.where(gn > 0, (gs / gn.clamp(min=1) > 0.5).long(), torch.full_like(gn, -1).long())
        other = (gid[:, None] >= 0) & (gid[None, :] >= 0) & (gid[:, None] != gid[None, :])
        sim = sim.masked_fill(other, -1e4)
        nbr = sim.topk(min(cfg.hard_ids, n_id), dim=1).indices          # includes the anchor itself
        del sim, other
        id_w = torch.zeros(n_id, dtype=torch.float64).index_add_(0, y.cpu(), p)
        per = max(1, cfg.bs // cfg.hard_ids)

    def hard_batch():
        a = torch.multinomial(id_w, 1).item()
        ids = nbr[a].repeat_interleave(per)
        r = (torch.rand(len(ids), device=dev_t) * cnt[ids]).long()
        return order[start[ids] + r]
    model = Head(data.dims[0], data.dims[1], cfg, n_id=int(data.y.max()) + 1).to(dev_t)
    ema = [q.detach().clone() for q in model.parameters()] if cfg.ema > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    spe = max(1, data.epoch_size // cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * spe, pct_start=0.1)
    gpos = {gv: torch.nonzero(g == gv).squeeze(1) for gv in (0, 1)}
    gw = {gv: p[gpos[gv].cpu()] for gv in (0, 1)}
    model.train()
    for ep in range(cfg.epochs):
        idx = torch.multinomial(p, spe * cfg.bs, replacement=True).to(dev_t).view(spe, cfg.bs)
        n_gb = int(round(cfg.gender_batches * spe))
        hb = torch.zeros(spe, dtype=torch.bool)
        hb[torch.randperm(spe)[:int(round(cfg.hard_batches * spe))]] = True
        tot = 0.0
        for k in range(spe):
            b = idx[k]
            if hb[k]:  # hard batch: neighbouring same-gender identities
                b = hard_batch()
            elif k < n_gb:  # single-gender batch: within-gender negatives only
                gv = k % 2
                b = gpos[gv][torch.multinomial(gw[gv], cfg.bs, replacement=True).to(dev_t)]
            bv = b
            if cfg.repair_p > 0:  # random voice of the same identity (other clip / video)
                yb = y[b]
                alt = order[start[yb] + (torch.rand(len(b), device=dev_t) * cnt[yb]).long()]
                bv = torch.where(torch.rand(len(b), device=dev_t) < cfg.repair_p, alt, b)
            zf, zv = model(xf(b), xv(bv))
            loss = supcon(zf, zv, y[b], cfg.temp)
            if cfg.proto_w > 0:  # AM-softmax identity loss on both modalities
                P = F.normalize(model.proto, dim=1)
                lf, lv = zf @ P.t(), zv @ P.t()
                oh = F.one_hot(y[b], P.shape[0]).float() * cfg.proto_m
                loss = loss + cfg.proto_w * (F.cross_entropy(30 * (lf - oh), y[b]) +
                                             F.cross_entropy(30 * (lv - oh), y[b])) / 2
            if cfg.wg > 0:
                gb = g[b]
                cross = (gb[:, None] != gb[None, :]) & (gb[:, None] >= 0) & (gb[None, :] >= 0) & (y[b][:, None] != y[b][None, :])
                loss = loss + cfg.wg * supcon(zf, zv, y[b], cfg.temp, mask=cross)
            if cfg.gender_adv > 0:
                m = g[b] >= 0
                za = torch.cat([GradRev.apply(zf[m], cfg.gender_adv), GradRev.apply(zv[m], cfg.gender_adv)])
                loss = loss + F.cross_entropy(model.adv(za), torch.cat([g[b][m], g[b][m]]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if ema is not None:  # EMA starts after 30% of the epochs (copy), then decays
                with torch.no_grad():
                    first = ep == int(0.3 * cfg.epochs) and k == 0
                    for e_, q in zip(ema, model.parameters()):
                        e_.copy_(q.detach()) if first else e_.lerp_(q.detach(), 1 - cfg.ema)
            tot += loss.item()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"    ep {ep + 1}/{cfg.epochs} loss {tot / spe:.3f}", flush=True)
    if ema is not None:
        with torch.no_grad():
            for e_, q in zip(ema, model.parameters()):
                q.copy_(e_)
    model.eval()
    return model


@torch.no_grad()
def score(model, f, v, dev_t):
    zf, zv = model(torch.tensor(f, device=dev_t), torch.tensor(v, device=dev_t))
    return (zf * zv).sum(1).cpu().numpy()


@torch.no_grad()
def score_windows(model, f, v, pid, dev_t):
    """Window-level scoring of each pair: mean of window cosines (wm) and cosine to the mean window
    embedding in head space (we)."""
    zf, _ = model(torch.tensor(f, device=dev_t), torch.zeros(len(f), v.shape[1], device=dev_t))
    zv = torch.cat([model(torch.zeros(1, f.shape[1], device=dev_t).expand(min(4096, len(v) - i), -1),
                          torch.tensor(v[i:i + 4096], device=dev_t))[1] for i in range(0, len(v), 4096)])
    p = torch.tensor(pid, device=dev_t)
    n = torch.bincount(p, minlength=len(f)).float()
    wm = torch.zeros(len(f), device=dev_t).index_add_(0, p, (zf[p] * zv).sum(1)) / n
    mz = F.normalize(torch.zeros(len(f), zv.shape[1], device=dev_t).index_add_(0, p, zv), dim=1)
    we = (zf * mz).sum(1)
    return wm.cpu().numpy(), we.cpu().numpy()


def eer(y, s):
    y = np.asarray(y, int)
    o = np.argsort(s, kind="mergesort")[::-1]
    s, y = np.asarray(s)[o], y[o]
    idx = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    tpr, fpr = tps / tps[-1], fps / fps[-1]
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def run(kw: dict, seeds: int, pack: Pack, out: Path, dev_t):
    t0 = time.time()
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
    cfg = Cfg(**kw)
    print(f"== {cfg.tag}", flush=True)
    data = Data(cfg, pack)
    dev = data.dev()
    devw = data.dev_windows()
    ho = data.heldout()
    acc, ho_s = None, None
    accw = {"wm": None, "we": None}
    for s in range(seeds):
        cfg.seed = cfg.seed0 + s
        m = train(cfg, data, dev_t)
        sc = {n: score(m, *dev[n], dev_t) for n in LISTS}
        acc = sc if acc is None else {n: acc[n] + sc[n] for n in LISTS}
        if devw is not None:
            r = {n: score_windows(m, *devw[n], dev_t) for n in LISTS}
            for j, k in enumerate(("wm", "we")):
                cur = {n: r[n][j] for n in LISTS}
                accw[k] = cur if accw[k] is None else {n: accw[k][n] + cur[n] for n in LISTS}
        if ho is not None:
            h = score(m, ho[0], ho[1], dev_t)
            ho_s = h if ho_s is None else ho_s + h
    out.mkdir(parents=True, exist_ok=True)
    extra = {} if ho is None else {"_ho_score": ho_s / seeds, "_ho_label": ho[2]}
    np.savez(out / f"{cfg.tag}.npz", **{n: acc[n] / seeds for n in LISTS}, **extra)
    for k, v in accw.items():
        if v is not None:
            np.savez(out / f"{cfg.tag}_{k}.npz", **{n: v[n] / seeds for n in LISTS})
    met = {"tag": cfg.tag, "secs": round(time.time() - t0), "n_pairs": int(len(data.y)),
           "n_ids": int(data.y.max() + 1), "vox1test_eer": None if ho is None else round(100 * eer(ho[2], ho_s), 2)}
    with open(out / "metrics.jsonl", "a") as f:
        f.write(json.dumps({**met, "cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}}) + "\n")
    print(f"[done] {met}", flush=True)
    return met
