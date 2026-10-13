"""Cross-modal heads trained on labelled training identities only (train + optional external sets).

A head maps face and voice embeddings into one space; the dev score is the cosine there.
Nothing here looks at dev inputs except the final forward pass (no test-time statistics).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import lib


@dataclass
class Cfg:
    face: tuple = ("vgg",)
    voice: tuple = ("wes",)
    ext: tuple = ()                 # external sets to add: "mav1", "mav3", "vox2t"
    face_aug: tuple = ()            # train_aug_* face copies (flip/bright/blur) where available
    voice_aug: tuple = ()           # train_aug_* voice copies (noise_20db/speed_09/speed_11)
    dim: int = 256
    hidden: int = 0                 # 0 = linear projection
    dropout: float = 0.0
    in_drop: float = 0.0
    loss: str = "supcon"            # supcon | proto | both
    proto_w: float = 1.0
    temp: float = 0.07
    epochs: int = 60
    bs: int = 512
    lr: float = 1e-3
    wd: float = 1e-4
    gender_adv: float = 0.0         # weight of a gradient-reversal gender adversary on both branches
    wg: float = 0.0                 # weight of a within-gender supcon term (cross-gender negatives masked)
    seed: int = 0
    tag: str = ""
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------ data
def _prep_fit(x: np.ndarray, enc: str = ""):
    if enc.startswith("hc_"):  # z-score with train statistics, unit expected norm
        return ("z", x.mean(0, keepdims=True), x.std(0, keepdims=True) + 1e-6)
    x = lib.l2n(x)
    return x.mean(0, keepdims=True)


def _prep(x, mu):
    if np.isnan(x).any():  # missing encoder block (zero after normalisation)
        out = np.zeros_like(x)
        ok = ~np.isnan(x).any(1)
        out[ok] = _prep(x[ok], mu)
        return out
    if isinstance(mu, tuple):
        return np.clip((x - mu[1]) / mu[2], -5, 5) / np.sqrt(x.shape[1])
    return lib.l2n(lib.l2n(x) - mu)


def _stack(encs, getter):
    parts = [getter(e) for e in encs]
    return parts


class Data:
    """Holds per-encoder normalised blocks for train (+ext) and the four dev lists."""

    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        m = lib.train_meta()
        spk = m.spk.values
        gen = (m.gender.values == "f").astype(np.int64)
        lang = np.zeros(len(m), np.int64)
        face_raw = {e: [lib.load(e, "train_real")] for e in cfg.face}
        voice_raw = {e: [lib.load(e, "train_real")] for e in cfg.voice}
        spk_l, gen_l, lang_l = [spk], [gen], [lang]
        # augmentation copies keep labels of train_real rows
        for a in cfg.face_aug:
            for e in cfg.face:
                face_raw[e].append(lib.load(e, f"train_aug_{a}"))
            for e in cfg.voice:
                voice_raw[e].append(lib.load(e, "train_real"))
            spk_l.append(spk); gen_l.append(gen); lang_l.append(lang)
        for a in cfg.voice_aug:
            for e in cfg.face:
                face_raw[e].append(lib.load(e, "train_real"))
            for e in cfg.voice:
                voice_raw[e].append(lib.load(e, f"train_aug_{a}"))
            spk_l.append(spk); gen_l.append(gen); lang_l.append(lang)
        for x in cfg.ext:
            meta = lib.ext_meta(x)
            for e in cfg.face + cfg.voice:
                raw = face_raw if e in cfg.face else voice_raw
                try:
                    raw[e].append(lib.ext_load(x, e))
                except (KeyError, FileNotFoundError):  # encoder missing for this set: zero block
                    raw[e].append(np.full((len(meta), raw[e][0].shape[1]), np.nan, np.float32))
            spk_l.append(meta.identity.astype(str).map(lambda s: f"{x}:{s}").values)
            # external gender: from voice gender classifier score when available, else unknown (-1)
            try:
                if "gender" in meta:
                    g = meta["gender"].map({"f": 1, "m": 0}).fillna(-1).astype(np.int64).values
                    raise StopIteration
                g = (lib.ext_load(x if x != "vox2t" else "vox2t_b", "mgender")[:, 0] > 0.5).astype(np.int64)
                if len(g) != len(meta):
                    g = -np.ones(len(meta), np.int64)
            except StopIteration:
                pass
            except Exception:
                g = -np.ones(len(meta), np.int64)
            gen_l.append(g)
            lang_l.append((~meta["lang"].astype(str).str.startswith("en")).astype(np.int64).values
                          if "lang" in meta else np.zeros(len(meta), np.int64))
        self.spk_str = np.concatenate(spk_l)
        uniq, self.y = np.unique(self.spk_str, return_inverse=True)
        self.n_id = len(uniq)
        self.gender = np.concatenate(gen_l)
        self.lang = np.concatenate(lang_l)
        # normalisation statistics from FLAG train_real only
        self.mu = {e: _prep_fit(face_raw[e][0], e) for e in cfg.face}
        self.mu.update({e: _prep_fit(voice_raw[e][0], e) for e in cfg.voice})
        self.Xf = np.concatenate([np.concatenate([_prep(b, self.mu[e]) for b in face_raw[e]]) for e in cfg.face], 1)
        self.Xv = np.concatenate([np.concatenate([_prep(b, self.mu[e]) for b in voice_raw[e]]) for e in cfg.voice], 1)
        self.n_flag = len(m)

    def dev(self, stem: str):
        f = np.concatenate([_prep(lib.load(e, stem), self.mu[e]) for e in self.cfg.face], 1)
        v = np.concatenate([_prep(lib.load(e, stem), self.mu[e]) for e in self.cfg.voice], 1)
        return f, v


# ------------------------------------------------------------------ model
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


def branch(i, cfg):
    if cfg.hidden:
        return nn.Sequential(nn.Dropout(cfg.in_drop), nn.Linear(i, cfg.hidden), nn.BatchNorm1d(cfg.hidden), nn.GELU(),
                             nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, cfg.dim))
    return nn.Sequential(nn.Dropout(cfg.in_drop), nn.Linear(i, cfg.dim))


class Head(nn.Module):
    def __init__(self, df, dv, n_id, cfg):
        super().__init__()
        self.f = branch(df, cfg)
        self.v = branch(dv, cfg)
        self.proto = nn.Parameter(torch.randn(n_id, cfg.dim) * 0.01)
        self.adv = nn.Linear(cfg.dim, 2)
        self.logit_scale = 1.0 / cfg.temp

    def forward(self, xf, xv):
        return F.normalize(self.f(xf), dim=1), F.normalize(self.v(xv), dim=1)


def supcon_xmodal(zf, zv, y, t, mask=None):
    """Cross-modal supervised contrastive: every same-identity (face, voice) pair in the batch is positive."""
    sim = zf @ zv.t() / t
    if mask is not None:  # drop masked negatives (other-gender pairs)
        sim = sim.masked_fill(mask, -1e4)
    pos = (y[:, None] == y[None, :]).float()
    lf = -(F.log_softmax(sim, 1) * pos).sum(1) / pos.sum(1)
    lv = -(F.log_softmax(sim.t(), 1) * pos).sum(1) / pos.sum(1)
    return (lf.mean() + lv.mean()) / 2


def train_head(cfg: Cfg, data: Data | None = None, verbose=False):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    data = data or Data(cfg)
    Xf = torch.tensor(data.Xf)
    Xv = torch.tensor(data.Xv)
    y = torch.tensor(data.y)
    g = torch.tensor(data.gender)
    model = Head(Xf.shape[1], Xv.shape[1], data.n_id, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    n = len(y)
    steps = cfg.epochs * max(1, n // cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.1)
    model.train()
    for ep in range(cfg.epochs):
        if cfg.extra.get("gender_batches"):  # each batch drawn from a single gender (unknown gender joins either)
            batches = []
            for gv in (0, 1):
                idx = torch.nonzero((g == gv) | (g < 0)).squeeze(1)
                idx = idx[torch.randperm(len(idx))]
                batches += [idx[j:j + cfg.bs] for j in range(0, len(idx) - cfg.bs + 1, cfg.bs)]
            order = torch.randperm(len(batches))[: max(1, n // cfg.bs)]
            batches = [batches[j] for j in order]
        else:
            perm = torch.randperm(n)
            batches = [perm[i * cfg.bs:(i + 1) * cfg.bs] for i in range(n // cfg.bs)]
        for b in batches:
            zf, zv = model(Xf[b], Xv[b])
            loss = 0.0
            if cfg.loss in ("supcon", "both"):
                loss = loss + supcon_xmodal(zf, zv, y[b], cfg.temp)
                if cfg.wg > 0:
                    gb, yb = g[b], y[b]
                    cross = (gb[:, None] != gb[None, :]) & (gb[:, None] >= 0) & (gb[None, :] >= 0)                         & (yb[:, None] != yb[None, :])
                    loss = loss + cfg.wg * supcon_xmodal(zf, zv, yb, cfg.temp, mask=cross)
            if cfg.loss in ("proto", "both"):
                P = F.normalize(model.proto, dim=1)
                loss = loss + cfg.proto_w * (F.cross_entropy(zf @ P.t() / cfg.temp, y[b])
                                             + F.cross_entropy(zv @ P.t() / cfg.temp, y[b])) / 2
            if cfg.gender_adv > 0:
                m = g[b] >= 0
                if m.any():
                    za = torch.cat([GradRev.apply(zf[m], cfg.gender_adv), GradRev.apply(zv[m], cfg.gender_adv)])
                    loss = loss + F.cross_entropy(model.adv(za), torch.cat([g[b][m], g[b][m]]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if verbose and (ep + 1) % 10 == 0:
            print(f"  ep {ep + 1} loss {float(loss):.3f}", flush=True)
    model.eval()
    return model, data


@torch.no_grad()
def embed(model, f, v):
    zf, zv = model(torch.tensor(f), torch.tensor(v))
    return zf.numpy(), zv.numpy()


@torch.no_grad()
def dev_scores(model, data):
    out = {}
    for name, stem, _ in lib.LISTS:
        f, v = data.dev(stem)
        zf, zv = embed(model, f, v)
        out[name] = (zf * zv).sum(1)
    return out
