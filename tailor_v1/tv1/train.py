"""GPU training loop. Each step samples B distinct identities, one face row and one voice row each."""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch

from tv1.model import Model, cosine_schedule
from tv1.split import _domain

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HOST_BANK_BYTES = 6 * 2**30


class Sampler:
    def __init__(self, rows: pd.DataFrame, x: np.ndarray, id_index: pd.Index, keep: np.ndarray):
        rows = rows[keep]
        cls = id_index.get_indexer(rows.identity)
        ok = cls >= 0
        bank_rows = rows.index.to_numpy()[ok]
        cls = cls[ok]
        order = np.argsort(cls, kind="stable")
        self.rows = torch.as_tensor(bank_rows[order], device=DEV)
        counts = np.bincount(cls, minlength=len(id_index))
        self.count = torch.as_tensor(counts, device=DEV)
        self.start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=DEV)
        # a bank larger than HOST_BANK_BYTES stays in host RAM and only the drawn rows go to the GPU each step
        # (the 12 GB card spilled to shared memory with ~8k-dim face banks: 5-10x slower). Same rows, same values.
        self.host = DEV == "cuda" and type(self) is Sampler and x.nbytes > HOST_BANK_BYTES
        self.x = torch.from_numpy(np.ascontiguousarray(x)) if self.host else to_gpu(x)

    def draw(self, ids: torch.Tensor) -> torch.Tensor:
        off = (torch.rand(len(ids), device=DEV) * self.count[ids]).long()
        r = self.rows[self.start[ids] + off]
        if self.host:
            return self.x.index_select(0, r.cpu()).to(DEV).float()
        return self.x[r].float()


class WindowSampler(Sampler):
    """Voice sampler that, with probability p, replaces the clip embedding by the mean of a random
    contiguous span of 1..max_span of its windows (renormalised per encoder block)."""

    def __init__(self, rows, x, id_index, keep, encoders, p: float, max_span: int = 4):
        super().__init__(rows, x, id_index, keep)
        from tv1.data import voice_windows

        W, st, ct = voice_windows(tuple(encoders))
        self.W = to_gpu(W)
        self.wst = torch.as_tensor(st, device=DEV)
        self.wct = torch.as_tensor(ct, device=DEV)
        self.p, self.max_span, self.k = p, max_span, len(encoders)
        dims = [cache_dim(e) for e in encoders]
        self.bounds = np.concatenate([[0], np.cumsum(dims)]).tolist()

    def draw(self, ids: torch.Tensor) -> torch.Tensor:
        off = (torch.rand(len(ids), device=DEV) * self.count[ids]).long()
        r = self.rows[self.start[ids] + off]
        x = self.x[r].float()
        use = torch.rand(len(ids), device=DEV) < self.p
        if use.any():
            rr = r[use]
            n = self.wct[rr]
            span = torch.minimum(n, (torch.rand(len(rr), device=DEV) * self.max_span).long() + 1)
            first = self.wst[rr] + (torch.rand(len(rr), device=DEV) * (n - span + 1)).long()
            j = torch.arange(self.max_span, device=DEV)
            mask = (j[None, :] < span[:, None]).float()
            idx = first[:, None] + j[None, :] * mask.long()  # first + j inside the span, else first (masked out)
            w = (self.W[idx].float() * mask[..., None]).sum(1) / span[:, None]
            r_ = math.sqrt(self.k)
            blocks = [torch.nn.functional.normalize(w[:, a:b], dim=-1) / r_ for a, b in zip(self.bounds[:-1], self.bounds[1:])]
            x[use] = torch.cat(blocks, 1)
        return x


def to_gpu(x: np.ndarray, chunk: int = 100000) -> torch.Tensor:
    """Copy a (possibly memory-mapped) array to the GPU in chunks, keeping its dtype."""
    out = torch.empty(x.shape, dtype=getattr(torch, str(x.dtype)), device=DEV)
    for a in range(0, len(x), chunk):
        out[a : a + chunk] = torch.from_numpy(np.ascontiguousarray(x[a : a + chunk])).to(DEV)
    return out


def cache_dim(encoder: str) -> int:
    from tv1.data import cache_emb

    return cache_emb("challenge", encoder).shape[1]


def identity_domains(rows: pd.DataFrame) -> pd.Series:
    return rows.drop_duplicates("identity").set_index("identity").source.map(_domain)


def fit(cfg: dict, fbank, vbank, held: set[str], log=print) -> tuple[Model, pd.Index]:
    tcfg = cfg["train"]
    torch.manual_seed(cfg.get("seed", 0))
    np.random.seed(cfg.get("seed", 0))
    fr, vr = fbank.rows.reset_index(drop=True), vbank.rows.reset_index(drop=True)
    use_aug = tcfg.get("aug", True)
    fkeep = ~fr.identity.isin(held).to_numpy() & (use_aug | ~fr.aug.to_numpy())
    vkeep = ~vr.identity.isin(held).to_numpy() & (use_aug | ~vr.aug.to_numpy())
    if tcfg.get("voice_filter") == "non_english_external":
        vkeep &= vr.english.to_numpy() | vr.source.isin(["challenge", "train_shift", "nym_aug_voices"]).to_numpy()
    ids = sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep]))
    id_index = pd.Index(ids)
    fs = Sampler(fr, fbank.x, id_index, fkeep)
    if tcfg.get("win_p", 0) > 0:
        vs = WindowSampler(vr, vbank.x, id_index, vkeep, cfg["voice"], tcfg["win_p"], tcfg.get("win_span", 4))
    else:
        vs = Sampler(vr, vbank.x, id_index, vkeep)

    from tv1.data import identity_gender

    sex = torch.as_tensor((identity_gender().reindex(id_index) == "m").to_numpy(), device=DEV)
    centers = (None, None)
    if cfg["model"].get("center"):
        centers = (make_center(cfg["face"], fbank, fkeep), make_center(cfg["voice"], vbank, vkeep))
    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(id_index), cfg["model"], centers).to(DEV)
    stages = tcfg.get("stages") or [tcfg]
    dom = identity_domains(vr[vkeep]).reindex(id_index).to_numpy()
    t0 = time.time()
    for si, st in enumerate(stages):
        st = {**tcfg, **st}
        w = np.array([st.get("domains", {}).get(d, 1.0) for d in dom], np.float64)
        wt = torch.as_tensor(w / w.sum(), device=DEV, dtype=torch.float32)
        n_active = int((w > 0).sum())
        batch = min(st.get("batch", 512), n_active)
        opt = torch.optim.AdamW(model.parameters(), lr=st.get("lr", 1e-3), weight_decay=st.get("wd", 1e-4))
        steps, warm = st.get("steps", 4000), st.get("warmup", 200)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, warm))
        model.train()
        for step in range(steps):
            k = st.get("per_id", 1)  # samples per identity (multi-positive SupCon); InfoNCE needs k=1
            y = torch.multinomial(wt, batch // k, replacement=False).repeat_interleave(k)
            out = model.loss(fs.draw(y), vs.draw(y), y, sex)
            opt.zero_grad(set_to_none=True)
            out["total"].backward()
            opt.step()
            sched.step()
            if (step + 1) % max(1, steps // 4) == 0:
                parts = " ".join(f"{k}={float(v):.3f}" for k, v in out.items())
                log(f"  stage {si} step {step + 1}/{steps} {parts} ({time.time() - t0:.0f}s)")
    model.eval()
    return model, id_index


def make_center(encoders: list[str], bank, keep: np.ndarray, n: int = 200000, nap_k: int = 0):
    """Center module with per-block means over (a sample of) the TRAINING rows."""
    from tv1.data import ATTR, cache_emb
    from tv1.model import Center

    emb = [e for e in encoders if e not in ATTR]
    k = len(emb)
    dims = [cache_emb("challenge", e).shape[1] for e in emb]
    starts = np.concatenate([[0], np.cumsum(dims)])
    blocks = [(int(starts[i]), int(starts[i + 1])) for i in range(k)]
    rows = np.flatnonzero(keep)
    rows = np.sort(np.random.default_rng(0).choice(rows, size=min(n, len(rows)), replace=False))
    tot = np.zeros(bank.x.shape[1], np.float64)
    for a in range(0, len(rows), 20000):
        tot += np.asarray(bank.x[rows[a : a + 20000]], np.float32).sum(0)
    mean = tot / len(rows)
    means = [torch.as_tensor((mean[a:b] * np.sqrt(k)).astype(np.float32)) for a, b in blocks]
    return Center(blocks, means, nap_k)


@torch.no_grad()
def project(tower, x: np.ndarray, batch: int = 65536) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch):
        out.append(tower(torch.as_tensor(np.asarray(x[i : i + batch]), device=DEV).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)
