"""GPU trainer with both recipes (tailor_v1 and nayeem_v1) as options.

cfg["train"] keys (defaults reproduce tailor_v1 identity-uniform sampling):
  shares: {group: share}      share of batch samples per source group (flag, mavv1, mavv2, mavv3, vox1test, vox2test,
                              vox2dev, voxblink2); a group missing from the dict is not used. None = all groups,
                              identity-uniform (tailor_v1).
  within: uniform | rows      inside a group: identities uniform, or proportional to their voice rows (nayeem pairs)
  replace: false              sample batch identities with replacement (multi-positive SupCon) or distinct (InfoNCE)
  aug: true                   keep FLAG augmented copies (nym aug faces/voices, train_shift)
  exclude: []                 source groups never used for training (e.g. [mavv2, vox1test])
  id_frac: {}                 fraction of identities kept per group ({external: 0.25} = every group but FLAG)
  id_groups: {}               {new_group: file}: the listed identities form their own group for `shares` (e.g. the
                              South Asian identities of VoxBlink2 and VoxCeleb2 dev, found by language ID)
  late: {from: 0.75, shares: {...}}   two-phase sampling: from that fraction of the steps on, identities are drawn with
                              these shares instead (e.g. a target-region-heavy mix at the end of training)
  keep_ids: {}                {group: file}: identities of that group not listed in the text file (one per line) are
                              dropped (fixed subsets, e.g. VoxBlink2 by language region)
  batch, steps, lr, wd, warmup (fraction if < 1, else steps)
  hard_batches: 0.0           fraction of batches = anchor identity + its nearest same-gender identities
  hard_ids: 64                identities per hard batch (each repeated batch // hard_ids times)
  win_p: 0.0, win_span: 1     voice: replace the clip embedding by the mean of 1..win_span of its windows
cfg["model"] keys: tower (dim, p_in, hidden, p_hidden, center) as tv1, plus
  tau: 0.07                   one loss: multi-positive SupCon (= symmetric InfoNCE when batch identities are distinct,
                              i.e. replace false and no hard batches)
  w_wg: 0.0                   extra term of the same loss with cross-gender negatives masked (within-gender)
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tv1.model import Model, cosine_schedule
from tv1.train import DEV, Sampler, cache_dim, make_center, to_gpu

GROUP_OF = {"challenge": "flag", "nym_aug_faces": "flag", "nym_aug_voices": "flag", "train_shift": "flag"}


def group(source: str) -> str:
    return GROUP_OF.get(source, "vox2dev" if source.startswith("vox2dev") else source)


def masked_supcon(f, v, y, tau, keep=None):
    """Bidirectional multi-positive SupCon; keep: optional (B, B) bool, negatives outside it are dropped."""
    logits = f @ v.T / tau
    pos = y[:, None] == y[None, :]
    if keep is not None:
        logits = logits.masked_fill(~(keep | pos), float("-inf"))
    posf = pos.float()

    def one(lg, p):
        logp = lg - torch.logsumexp(lg, dim=1, keepdim=True)
        return -((logp.masked_fill(p == 0, 0) * p).sum(1) / p.sum(1)).mean()

    return 0.5 * (one(logits, posf) + one(logits.T, posf.T))


class WindowSampler(Sampler):
    """Voice sampler: with probability p the embedding-encoder part of a row is replaced by the mean of a random
    span of 1..span of its windows (each block renormalised); attribute columns stay from the clip."""

    def __init__(self, rows, x, id_index, keep, encoders, p: float, span: int = 1):
        super().__init__(rows, x, id_index, keep)
        from tv1.data import ATTR, voice_windows

        emb = tuple(e for e in encoders if e not in ATTR)
        W, st, ct = voice_windows(emb)
        self.W, self.wst, self.wct = to_gpu(W), torch.as_tensor(st, device=DEV), torch.as_tensor(ct, device=DEV)
        self.p, self.span, self.k = p, span, len(emb)
        dims = [cache_dim(e) for e in emb]
        self.bounds = np.concatenate([[0], np.cumsum(dims)]).tolist()

    def draw(self, ids: torch.Tensor) -> torch.Tensor:
        off = (torch.rand(len(ids), device=DEV) * self.count[ids]).long()
        r = self.rows[self.start[ids] + off]
        x = self.x[r].float()
        use = (torch.rand(len(ids), device=DEV) < self.p) & (self.wct[r] > 0)
        if use.any():
            rr = r[use]
            n = self.wct[rr]
            span = torch.minimum(n, (torch.rand(len(rr), device=DEV) * self.span).long() + 1)
            first = self.wst[rr] + (torch.rand(len(rr), device=DEV) * (n - span + 1)).long()
            j = torch.arange(self.span, device=DEV)
            mask = (j[None, :] < span[:, None]).float()
            w = (self.W[first[:, None] + j[None, :] * mask.long()].float() * mask[..., None]).sum(1) / span[:, None]
            blocks = [F.normalize(w[:, a:b], dim=-1) / math.sqrt(self.k) for a, b in zip(self.bounds[:-1], self.bounds[1:])]
            x[use, : self.bounds[-1]] = torch.cat(blocks, 1)
        return x


def identity_weights(vr: pd.DataFrame, id_index: pd.Index, tcfg: dict) -> np.ndarray:
    """Sampling weight per identity from group shares (tv1 default: uniform over identities)."""
    first = vr.drop_duplicates("identity").set_index("identity").source.map(group).reindex(id_index)
    if tcfg.get("id_groups"):
        from tv1 import data as D

        for g, f in tcfg["id_groups"].items():
            first[first.index.isin(set((D.REPO / f).read_text().split()))] = g
    shares = tcfg.get("shares")
    if not shares:
        return np.ones(len(id_index)) / len(id_index)
    rows = vr.identity.value_counts().reindex(id_index).fillna(0).to_numpy(np.float64)
    w = np.zeros(len(id_index))
    for g, s in shares.items():
        m = (first == g).to_numpy()
        if not m.any() or s <= 0:
            continue
        base = rows[m] if tcfg.get("within", "uniform") == "rows" else np.ones(m.sum())
        w[m] = s * base / base.sum()
    return w / w.sum()


def subsample_ids(vr: pd.DataFrame, id_index: pd.Index, frac: dict) -> pd.Index:
    """Keep a fixed fraction of the identities per source group (identity-scaling curve). Key 'external' = every
    group but FLAG. Membership is a hash of the identity name, so smaller fractions are subsets of larger ones."""
    import hashlib

    grp = vr.drop_duplicates("identity").set_index("identity").source.map(group).reindex(id_index)
    f = grp.map(lambda g: frac.get(g, frac.get("external", 1.0) if g != "flag" else 1.0)).to_numpy(np.float64)
    u = np.array([int(hashlib.md5(i.encode()).hexdigest()[:8], 16) / 2**32 for i in id_index])
    return id_index[u < f]


def keep_listed(vr: pd.DataFrame, id_index: pd.Index, files: dict) -> pd.Index:
    """Drop the identities of each listed group that are not in its id file."""
    from tv1 import data as D

    grp = vr.drop_duplicates("identity").set_index("identity").source.map(group).reindex(id_index)
    ok = np.ones(len(id_index), bool)
    for g, f in files.items():
        keep = set((D.REPO / f).read_text().split())
        ok &= ~((grp == g).to_numpy() & ~id_index.isin(keep))
    return id_index[ok]


def fill_nap(center, bank, vr: pd.DataFrame, keep: np.ndarray, nap: dict, log=print) -> None:
    """Voice nuisance attribute projection (tailor_v5), from TRAINING rows only. Per encoder block, the top-k
    directions of within-identity differences of clip means, after the block's centering + L2:
      mode lang (default): an identity's English clips minus its non-English clips (language shift of one speaker)
      mode session: two random halves of an identity's English clips (same language: session/channel control)
      mode random: k random orthonormal directions (dimension-loss control)
    nap: {k, mode, per (clips per side, 8), min_rows (2), max_ids (4000)}."""
    k, mode = int(nap["k"]), nap.get("mode", "lang")
    per, mr, cap = int(nap.get("per", 8)), int(nap.get("min_rows", 2)), int(nap.get("max_ids", 4000))
    rng = np.random.default_rng(0)
    if mode == "random":
        for i, (a, b) in enumerate(center.blocks):
            q, _ = np.linalg.qr(rng.standard_normal((b - a, k)))
            getattr(center, f"p{i}").copy_(torch.as_tensor(q, dtype=torch.float32))
        log(f"  nap random k={k}")
        return
    d = pd.DataFrame({"i": vr.identity.to_numpy(), "en": vr.english.to_numpy(), "row": np.arange(len(vr))})[keep]
    if mode == "session":
        d = d[d.en].sample(frac=1.0, random_state=0)
        d["en"] = d.groupby("i").cumcount() % 2 == 0
    c = d.groupby(["i", "en"]).size().unstack(fill_value=0)
    ok = c.index[(c.get(True, 0) >= mr) & (c.get(False, 0) >= mr)].to_numpy()
    ok = rng.permutation(ok)[:cap]
    d = d[d.i.isin(set(ok))].sample(frac=1.0, random_state=1).groupby(["i", "en"]).head(per).sort_values("row")
    x = np.asarray(bank.x[d.row.to_numpy()], np.float32)
    r = math.sqrt(center.k)
    for i, (a, b) in enumerate(center.blocks):
        y = x[:, a:b] * r - getattr(center, f"m{i}").cpu().numpy()
        y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-12
        m = pd.DataFrame(y).groupby([d.i.to_numpy(), d.en.to_numpy()]).mean()
        diff = m.xs(True, level=1).to_numpy() - m.xs(False, level=1).loc[m.xs(True, level=1).index].to_numpy()
        _, sv, vt = np.linalg.svd(diff, full_matrices=False)
        getattr(center, f"p{i}").copy_(torch.as_tensor(vt[:k].T.copy(), dtype=torch.float32))
        if i == 0:
            log(f"  nap {mode} k={k}: {len(ok)} identities, {len(d)} clips; block0 top-k energy "
                f"{float((sv[:k] ** 2).sum() / (sv ** 2).sum()):.2f}")


def centroids(bank, rows_mask: np.ndarray, cls: np.ndarray, n_id: int, width: int) -> torch.Tensor:
    """Per identity: mean of the first encoder block (first `width` columns) over its training rows, L2."""
    idx = np.flatnonzero(rows_mask)
    c = np.zeros((n_id, width), np.float64)
    for a in range(0, len(idx), 100000):
        j = idx[a : a + 100000]
        np.add.at(c, cls[j], np.asarray(bank.x[j, :width], np.float32))
    return F.normalize(torch.as_tensor(c, dtype=torch.float32, device=DEV), dim=1)


def fit(cfg: dict, fbank, vbank, held: set[str], seed: int, log=print):
    from tv1.data import identity_gender

    tcfg, mcfg = cfg["train"], cfg["model"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    fr, vr = fbank.rows.reset_index(drop=True), vbank.rows.reset_index(drop=True)
    excl = set(tcfg.get("exclude", []))
    use_aug = tcfg.get("aug", True)
    fkeep = ~fr.identity.isin(held).to_numpy() & (use_aug | ~fr.aug.to_numpy()) & ~fr.source.map(group).isin(excl).to_numpy()
    vkeep = ~vr.identity.isin(held).to_numpy() & (use_aug | ~vr.aug.to_numpy()) & ~vr.source.map(group).isin(excl).to_numpy()
    if tcfg.get("voice_filter") == "non_english_external":
        vkeep &= vr.english.to_numpy() | (vr.source.map(group) == "flag").to_numpy()
    id_index = pd.Index(sorted(set(fr.identity[fkeep]) & set(vr.identity[vkeep])))
    if tcfg.get("id_frac"):
        id_index = subsample_ids(vr[vkeep], id_index, tcfg["id_frac"])
    if tcfg.get("keep_ids"):
        id_index = keep_listed(vr[vkeep], id_index, tcfg["keep_ids"])
    w = identity_weights(vr[vkeep], id_index, tcfg)
    active = int((w > 0).sum())
    fs = Sampler(fr, fbank.x, id_index, fkeep)
    if tcfg.get("win_p", 0) > 0:
        vs = WindowSampler(vr, vbank.x, id_index, vkeep, cfg["voice"], tcfg["win_p"], tcfg.get("win_span", 1))
    else:
        vs = Sampler(vr, vbank.x, id_index, vkeep)
    sex = torch.as_tensor((identity_gender().reindex(id_index) == "m").to_numpy(), device=DEV)
    centers = (None, None)
    if mcfg.get("center", True):
        nap = mcfg.get("nap") or {}
        centers = (make_center(cfg["face"], fbank, fkeep),
                   make_center(cfg["voice"], vbank, vkeep, nap_k=int(nap.get("k", 0))))
        if nap.get("k"):
            fill_nap(centers[1], vbank, vr, vkeep & vr.identity.isin(id_index).to_numpy(), nap, log)
    model = Model(fbank.x.shape[1], vbank.x.shape[1], len(id_index), {**mcfg, "w_cls": 0.0}, centers).to(DEV)

    batch, steps = tcfg.get("batch", 512), tcfg.get("steps", 4000)
    replace = tcfg.get("replace", False)
    if not replace:
        batch = min(batch, active)
    warm = tcfg.get("warmup", 200)
    warm = int(warm * steps) if warm < 1 else int(warm)
    wt = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    late = tcfg.get("late")
    late_step, wt_late = steps, wt
    if late:
        late_step = int(float(late.get("from", 0.75)) * steps)
        wl = identity_weights(vr[vkeep], id_index, {**tcfg, "shares": late["shares"]})
        wt_late = torch.as_tensor(wl, dtype=torch.float32, device=DEV)

    hb, nbr = tcfg.get("hard_batches", 0.0), None
    if hb > 0:
        k = min(tcfg.get("hard_ids", 64), len(id_index))
        fcls = id_index.get_indexer(fr.identity)
        vcls = id_index.get_indexer(vr.identity)
        fw, vw = cache_dim(cfg["face"][0]), cache_dim(cfg["voice"][0])
        cf = centroids(fbank, fkeep & (fcls >= 0), fcls, len(id_index), fw)
        cv = centroids(vbank, vkeep & (vcls >= 0), vcls, len(id_index), vw)
        sim = cf @ cf.T + cv @ cv.T
        sim = sim.masked_fill(sex[:, None] != sex[None, :], -1e4)
        nbr = sim.topk(k, dim=1).indices  # includes the anchor itself
        del sim
        per = max(1, batch // k)

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.get("lr", 1e-3), weight_decay=tcfg.get("wd", 1e-4))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_schedule(s, steps, max(1, warm)))
    tau, w_wg = mcfg.get("tau", 0.07), mcfg.get("w_wg", 0.0)
    model.train()
    t0 = time.time()
    for step in range(steps):
        if nbr is not None and torch.rand(()) < hb:
            a = torch.multinomial(wt, 1)
            y = nbr[a[0]].repeat_interleave(per)
        else:
            y = torch.multinomial(wt_late if step >= late_step else wt, batch, replacement=replace)
        f, v = model.face(fs.draw(y)), model.voice(vs.draw(y))
        loss = masked_supcon(f, v, y, tau)  # equals symmetric InfoNCE when the batch identities are distinct
        if w_wg:
            g = sex[y]
            loss = loss + w_wg * masked_supcon(f, v, y, tau, keep=g[:, None] == g[None, :])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % max(1, steps // 4) == 0:
            log(f"  seed {seed} step {step + 1}/{steps} loss={float(loss):.3f} ({time.time() - t0:.0f}s)")
    model.eval()
    return model, id_index
