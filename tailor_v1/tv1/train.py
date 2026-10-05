"""GPU training loop. Each step samples B distinct identities, one face row and one voice row each."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from tv1.model import Model, cosine_schedule
from tv1.split import _domain

DEV = "cuda" if torch.cuda.is_available() else "cpu"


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
        self.x = torch.as_tensor(np.ascontiguousarray(x), device=DEV)

    def draw(self, ids: torch.Tensor) -> torch.Tensor:
        off = (torch.rand(len(ids), device=DEV) * self.count[ids]).long()
        return self.x[self.rows[self.start[ids] + off]].float()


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
    vs = Sampler(vr, vbank.x, id_index, vkeep)

    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(id_index), cfg["model"]).to(DEV)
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
            y = torch.multinomial(wt, batch, replacement=False)
            out = model.loss(fs.draw(y), vs.draw(y), y)
            opt.zero_grad(set_to_none=True)
            out["total"].backward()
            opt.step()
            sched.step()
            if (step + 1) % max(1, steps // 4) == 0:
                parts = " ".join(f"{k}={float(v):.3f}" for k, v in out.items())
                log(f"  stage {si} step {step + 1}/{steps} {parts} ({time.time() - t0:.0f}s)")
    model.eval()
    return model, id_index


@torch.no_grad()
def project(tower, x: np.ndarray, batch: int = 65536) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch):
        out.append(tower(torch.as_tensor(np.asarray(x[i : i + batch]), device=DEV).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), np.float32)
