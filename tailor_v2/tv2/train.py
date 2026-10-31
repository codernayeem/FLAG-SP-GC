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
  attr_neg: {w: 0.3, band: 5} (tailor_v5 C1) extra loss term (weight w) whose negatives are only ATTRIBUTE-MATCHED
                              identities: same gender and |identity age gap| <= band years (identity age = mean MiVOLO
                              face age of its training rows). Forces identity cues beyond gender and age.
  attr_batches: {p: 0.25, band: 5}  (tailor_v5 C1) fraction p of batches = one anchor identity (by the share weights)
                              + distinct identities of the same gender within band years of its age
cfg["model"] keys: tower (dim, p_in, hidden, p_hidden, center) as tv1, plus
  tau: 0.07                   one loss: multi-positive SupCon (= symmetric InfoNCE when batch identities are distinct,
                              i.e. replace false and no hard batches)
  w_wg: 0.0                   extra term of the same loss with cross-gender negatives masked (within-gender)
tailor_v5 D (fusion and loss study; every option off by default, defaults reproduce the runs before it):
  model: fusion: concat | late | gated | attn   how the encoder blocks are fused (tv1.model.FusionTower)
         block_drop: p, block_gate: true        encoder-block dropout / learned block weights on the concat tower
         adapter: h                             residual MLP after the linear projection (zero-initialised)
         loss: supcon | siglip                  siglip = pairwise sigmoid loss with learned scale and bias
         learn_tau: true                        learned temperature (init tau)
         nce_margin: m                          additive margin on the positive cosine (AM-InfoNCE)
         hcl_beta: b                            hard-negative reweighting of the contrastive negatives
         label_smooth: e                        label smoothing of the contrastive targets
         w_proxy: w                             + identity-proxy AAM loss on both towers (shared classifier, margin/scale)
         w_intra: w                             + face-face and voice-voice SupCon between two rows of each identity
         rkd: {w, mode: cross|self, t: 0.1}     + relation distillation: the batch similarity structure of one tower
                                                follows the fixed input similarities of the OTHER modality (cross) or of
                                                its own input (self)
         w_unif: w                              + uniformity (Wang & Isola 2020) of each tower's embeddings
         w_block: w                             (fusion towers) + the contrastive loss on every encoder block's projection
         gadv: {w}                              + gender adversary on both embeddings through gradient reversal
  train: xbm: {size: 4096, start: 0.25}         cross-batch memory: detached embeddings of the last steps as extra
                                                negatives (and same-identity positives), from that fraction of steps on
         mixup: {frac: 0.25, alpha: 0.4}        + mixed identities: face and voice inputs of two identities mixed with the
                                                same weight form a new synthetic pair; its parents are not its negatives
         ema: 0.999                             evaluate the exponential moving average of the weights
         same_video: 0.5                        (tailor_v7 E11) fraction of batch identities whose voice row is drawn
                                                from the same video as their face row (sources with video ids; FLAG has
                                                none and keeps independent draws)
         pair_level: video | segment            (tailor_v8) segment: the same speech segment where known (FLAG
                                                train pairs, VoxCeleb2 clips, VoxBlink2 segments), else the same video
         pair_groups: [flag]                    (tailor_v8) segment pairing only for these source groups
         drop: path                             (tailor_v9) parquet (kind face|voice|id, source, key): training rows
                                                (key = sha1) and identities (key = identity) never used; held-out
                                                identities are excluded before, so CV trials never change
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tv1.model import FusionTower, GradReverse, Model, cosine_schedule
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


def contrast(q, k, yq, yk, tau, keep=None, margin: float = 0.0, beta: float = 0.0, ls: float = 0.0):
    """One direction of multi-positive SupCon: rows q against columns k, positives = same identity label.
    keep: (Bq, Bk) bool, negatives outside it are dropped. margin: subtracted from positive cosines. beta: negative j
    of row i weighted by exp(beta * logit_ij), normalised to mean 1 (Robinson et al. 2021). ls: label smoothing over
    the kept columns. With the defaults it equals one half of masked_supcon."""
    s = q @ k.T
    pos = yq[:, None] == yk[None, :]
    lg = (s - margin * pos) / tau
    if keep is not None:
        lg = lg.masked_fill(~(keep | pos), float("-inf"))
    valid = torch.isfinite(lg)
    if beta:
        neg = valid & ~pos
        w = (beta * lg.detach()).masked_fill(~neg, float("-inf"))
        w = w - torch.logsumexp(w, 1, keepdim=True) + torch.log(neg.sum(1, keepdim=True).clamp(min=1).float())
        lg = lg + torch.nan_to_num(w.masked_fill(~neg, 0.0))
    logp = lg - torch.logsumexp(lg, 1, keepdim=True)
    t = pos.float() / pos.sum(1, keepdim=True)
    if ls:
        t = (1 - ls) * t + ls * valid.float() / valid.sum(1, keepdim=True)
    return -(logp.masked_fill(~valid, 0.0) * t).sum(1).mean()


def siglip(f, v, y, log_t, b):
    """Pairwise sigmoid loss (Zhai et al. 2023): every (face, voice) pair of the batch is a binary match decision."""
    z = 2.0 * (y[:, None] == y[None, :]).float() - 1.0
    return -F.logsigmoid(z * (f @ v.T * log_t.exp() + b)).sum(1).mean()


def uniformity(z):
    """log mean exp(-2 |zi - zj|^2) over distinct rows (L2 embeddings: |zi - zj|^2 = 2 - 2 cos)."""
    n = len(z)
    off = ~torch.eye(n, dtype=torch.bool, device=z.device)
    return torch.logsumexp((4.0 * (z @ z.T) - 4.0)[off], 0) - math.log(n * (n - 1))


def relation_kd(student, teacher, y, ts: float, tt: float):
    """Cross-entropy between the row softmax of the teacher's and the student's similarity matrices over the batch
    (self and same-identity columns removed); the teacher is fixed."""
    same = y[:, None] == y[None, :]
    lt = (teacher @ teacher.T / tt).masked_fill(same, float("-inf"))
    lst = (student @ student.T / ts).masked_fill(same, float("-inf")).log_softmax(1)
    return -(lt.softmax(1) * lst.masked_fill(same, 0.0)).sum(1).mean()


def embed(tower, x):
    """(L2 embedding, L2 per-block tokens or None)."""
    if isinstance(tower, FusionTower):
        z, t = tower.fuse(x)
        return F.normalize(z, dim=-1), F.normalize(t, dim=-1)
    return tower(x), None


def mix_identities(xf, xv, y, n_ids: int, frac: float, alpha: float):
    """Synthetic identities: pairs (a, b) of batch rows of different identities, face and voice inputs mixed with the
    same weight. Returns the extended inputs and labels, and the keep mask that drops every pair that shares a parent
    identity (a mixed sample is not a negative of its parents, nor of another mix of them)."""
    m = max(1, int(len(y) * frac))
    a = torch.randint(len(y), (m,), device=y.device)
    b = torch.randint(len(y), (m,), device=y.device)
    ok = y[a] != y[b]
    a, b = a[ok], b[ok]
    lam = torch.distributions.Beta(alpha, alpha).sample((len(a), 1)).to(xf.device)
    xf2 = torch.cat([xf, lam * xf[a] + (1 - lam) * xf[b]])
    xv2 = torch.cat([xv, lam * xv[a] + (1 - lam) * xv[b]])
    y2 = torch.cat([y, n_ids + torch.arange(len(a), device=y.device)])
    par = torch.cat([torch.stack([y, y], 1), torch.stack([y[a], y[b]], 1)])
    share = (par[:, None, :, None] == par[None, :, None, :]).any(-1).any(-1)
    return xf2, xv2, y2, ~share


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


class VideoPairs:
    """For each face bank row, the voice bank rows of the same identity and video (empty when the source has no video
    ids, the video has no kept voice row, or the identity is not trained)."""

    def __init__(self, fr: pd.DataFrame, fkeep: np.ndarray, vr: pd.DataFrame, vkeep: np.ndarray, id_index: pd.Index):
        v = vr[vkeep & vr.identity.isin(id_index).to_numpy() & (vr.video.astype(str) != "").to_numpy()]
        codes, keys = pd.factorize(v.identity.astype(str) + "|" + v.video.astype(str))
        order = np.argsort(codes, kind="stable")
        counts = np.bincount(codes, minlength=len(keys))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        k = pd.Index(keys).get_indexer(fr.identity.astype(str) + "|" + fr.video.astype(str))
        k[~fkeep | (fr.video.astype(str) == "").to_numpy()] = -1
        self.vrows = torch.as_tensor(v.index.to_numpy()[order], device=DEV)
        self.start = torch.as_tensor(np.where(k >= 0, starts[np.maximum(k, 0)], 0), device=DEV)
        self.count = torch.as_tensor(np.where(k >= 0, counts[np.maximum(k, 0)], 0), device=DEV)

    def voice_rows(self, frows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(has, rows): whether each face row has a same-video voice row, and one drawn uniformly (0 where none)."""
        n = self.count[frows]
        has = n > 0
        off = (torch.rand(len(frows), device=frows.device) * n).long()
        idx = (self.start[frows] + off).clamp(max=max(len(self.vrows) - 1, 0))
        return has, torch.where(has, self.vrows[idx], torch.zeros_like(idx))


class LinkPairs(VideoPairs):
    """VideoPairs from explicit (face bank row, voice bank row) links (tailor_v8 segment-level pairing)."""

    def __init__(self, f: np.ndarray, v: np.ndarray, n_face: int):
        order = np.lexsort((v, f))
        f, v = f[order], v[order]
        counts = np.bincount(f, minlength=n_face)
        self.vrows = torch.as_tensor(v, device=DEV)
        self.start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=DEV)
        self.count = torch.as_tensor(counts, device=DEV)


FLAG_TRAIN_LIST = "tailor_data/raw/challenge/data/train_set/train_set/train_English.txt"


def flag_train_pairs() -> pd.DataFrame:
    """The organisers' 6,485 FLAG train pairs as (face_sha1, voice_sha1): a face frame and the voice of its segment.
    Hashed once from the list's files and cached in tailor_data/work/."""
    import hashlib

    from tv1 import data as D

    cache = D.REPO / "tailor_data" / "work" / "flag_train_pairs.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    lst = D.REPO / FLAG_TRAIN_LIST
    df = pd.read_csv(lst, sep=" ", header=None, names=["pair_id", "label", "voice", "face", "identity", "cls"])

    def h(p):
        return hashlib.sha1((lst.parent / p).read_bytes()).hexdigest()

    out = pd.DataFrame({"face_sha1": df.face.map(h), "voice_sha1": df.voice.map(h)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def segment_keys(source: str, modality: str) -> pd.DataFrame:
    """(sha1, key) of one source: the face and voice of a key come from the same speech segment where the items
    say so (VoxCeleb2 clip uid, VoxBlink2 segment uid, FLAG train pairs), else from the same video (MAV-Celeb,
    VoxCeleb1 test)."""
    from tv1 import data as D

    if source == "challenge":
        p = flag_train_pairs()
        return pd.DataFrame({"sha1": p[f"{modality}_sha1"], "key": p.voice_sha1})
    df = pd.read_parquet(D.FEAT / source / f"items_{modality}.parquet")
    if "clip" in df:
        key = df.uid.astype(str)
    elif source == "voxblink2":
        key = df.uid.astype(str).str.split(":", n=1).str[1]
    else:
        key = df.identity.astype(str) + "|" + df.video.astype(str)
    return pd.DataFrame({"sha1": df.sha1.to_numpy(), "key": key.to_numpy()}).drop_duplicates()


def segment_links(fr: pd.DataFrame, fkeep: np.ndarray, vr: pd.DataFrame, vkeep: np.ndarray, id_index: pd.Index,
                  log=print, groups=None) -> tuple[np.ndarray, np.ndarray]:
    """(face rows, voice rows) of every same-segment (else same-video) face/voice pair of the trained rows; groups:
    only these source groups (e.g. [flag]), None = all."""
    okf = fkeep & fr.identity.isin(id_index).to_numpy()
    okv = vkeep & vr.identity.isin(id_index).to_numpy()
    fs, vs = [], []
    for source in sorted(set(fr.source[okf]) & set(vr.source[okv])):
        if groups is not None and group(source) not in groups:
            continue
        a = fr[okf & (fr.source == source).to_numpy()]
        b = vr[okv & (vr.source == source).to_numpy()]
        a = pd.DataFrame({"f": a.index.to_numpy(), "sha1": a.sha1.to_numpy()}).merge(segment_keys(source, "face"), on="sha1")
        b = pd.DataFrame({"v": b.index.to_numpy(), "sha1": b.sha1.to_numpy()}).merge(segment_keys(source, "voice"), on="sha1")
        m = a[["f", "key"]].drop_duplicates().merge(b[["v", "key"]].drop_duplicates(), on="key")[["f", "v"]].drop_duplicates()
        # a file shared by two identities (16 MAV v2/v3 links) keeps only one identity in rows_table: drop such links
        m = m[fr.identity.to_numpy()[m.f.to_numpy()] == vr.identity.to_numpy()[m.v.to_numpy()]]
        log(f"  pairs {source}: {len(m)} links, {m.f.nunique()} of {int((okf & (fr.source == source).to_numpy()).sum())} face rows")
        fs.append(m.f.to_numpy())
        vs.append(m.v.to_numpy())
    return np.concatenate(fs), np.concatenate(vs)


def draw_rows(s: Sampler, ids: torch.Tensor) -> torch.Tensor:
    """The bank rows Sampler.draw would read (same random stream)."""
    off = (torch.rand(len(ids), device=DEV) * s.count[ids]).long()
    return s.rows[s.start[ids] + off]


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


def apply_drop(path: str, fr: pd.DataFrame, fkeep: np.ndarray, vr: pd.DataFrame, vkeep: np.ndarray, log=print):
    """tailor_v9 data filters: remove listed rows / identities from the training masks."""
    from tv1 import data as D

    d = pd.read_parquet(D.REPO / path)
    ids = set(d.key[d.kind == "id"])
    out = []
    for kind, r, keep in (("face", fr, fkeep), ("voice", vr, vkeep)):
        k = d[d.kind == kind]
        hit = pd.MultiIndex.from_frame(r[["source", "sha1"]]).isin(pd.MultiIndex.from_arrays([k.source, k.key]))
        hit |= r.identity.isin(ids).to_numpy()
        log(f"drop {path}: {kind} {int((keep & hit).sum())} of {int(keep.sum())} training rows")
        out.append(keep & ~hit)
    return out[0], out[1]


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
    if tcfg.get("drop"):
        fkeep, vkeep = apply_drop(tcfg["drop"], fr, fkeep, vr, vkeep, log)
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
    sv = float(tcfg.get("same_video", 0.0))
    vp = None
    if sv > 0 and tcfg.get("pair_level", "video") == "segment":
        vp = LinkPairs(*segment_links(fr, fkeep, vr, vkeep, id_index, log, tcfg.get("pair_groups")), len(fr))
    elif sv > 0:
        vp = VideoPairs(fr, fkeep, vr, vkeep, id_index)
    an, ab = tcfg.get("attr_neg") or {}, tcfg.get("attr_batches") or {}
    if an.get("w") or ab.get("p"):
        from tv1.attrs import attr

        fa = fr[fkeep & ~fr.aug.to_numpy()]
        age = pd.Series(attr("face", "age", fa.source.to_numpy(), fa.sha1.to_numpy()), index=fa.identity.to_numpy())
        age = age.groupby(level=0).mean().reindex(id_index)
        age_t = torch.as_tensor(age.fillna(age.median()).to_numpy(np.float32), device=DEV)
        log(f"  identity ages: median {float(age.median()):.1f}, {int(age.isna().sum())} missing (median used)")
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
    xbm, mx, ema_d = tcfg.get("xbm") or {}, tcfg.get("mixup") or {}, float(tcfg.get("ema", 0.0))
    xbm_start = int(float(xbm.get("start", 0.25)) * steps)
    mem = {"f": None, "v": None, "y": None}
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema_d else None
    model.train()
    t0 = time.time()
    for step in range(steps):
        if nbr is not None and torch.rand(()) < hb:
            a = torch.multinomial(wt, 1)
            y = nbr[a[0]].repeat_interleave(per)
        elif ab.get("p") and torch.rand(()) < ab["p"]:
            ww = wt_late if step >= late_step else wt
            a = torch.multinomial(ww, 1)[0]
            ok = (sex == sex[a]) & ((age_t - age_t[a]).abs() <= ab.get("band", 5))
            wm = ww * ok
            y = torch.multinomial(wm, min(batch, int((wm > 0).sum())), replacement=False)
        else:
            y = torch.multinomial(wt_late if step >= late_step else wt, batch, replacement=replace)
        if mx:
            xf, xv = fs.draw(y), vs.draw(y)
            xf2, xv2, ym, keep = mix_identities(xf, xv, y, len(id_index), float(mx.get("frac", 0.25)),
                                                float(mx.get("alpha", 0.4)))
            fm, tfm = embed(model.face, xf2)
            vm, tvm = embed(model.voice, xv2)
            f, v, tf, tv = fm[: len(y)], vm[: len(y)], tfm, tvm
            loss = main_loss(model, mcfg, fm, vm, ym, keep, mem if step >= xbm_start else None)
        elif vp is not None:
            rf = draw_rows(fs, y)
            xf = fs.x[rf].float()
            f, tf = embed(model.face, xf)
            xv = vs.draw(y)
            has, rv = vp.voice_rows(rf)
            use = has & (torch.rand(len(y), device=DEV) < sv)
            xv[use] = vs.x[rv[use]].float()
            v, tv = embed(model.voice, xv)
            loss = main_loss(model, mcfg, f, v, y, None, mem if step >= xbm_start else None)
        else:
            # draw, embed, draw, embed: the random stream of the trainer before tailor_v5 D (bit-identical defaults)
            xf = fs.draw(y)
            f, tf = embed(model.face, xf)
            xv = vs.draw(y)
            v, tv = embed(model.voice, xv)
            loss = main_loss(model, mcfg, f, v, y, None, mem if step >= xbm_start else None)
        loss = loss + aux_losses(model, mcfg, f, v, y, xf, xv, tf, tv, fs, vs, sex)
        if xbm:
            n = int(xbm.get("size", 4096))
            for k_, z in (("f", f), ("v", v), ("y", y)):
                z = z.detach()
                mem[k_] = z if mem[k_] is None else torch.cat([z, mem[k_]])[:n]
        if w_wg:
            g = sex[y]
            loss = loss + w_wg * masked_supcon(f, v, y, tau, keep=g[:, None] == g[None, :])
        if an.get("w"):
            g, ag = sex[y], age_t[y]
            keep = (g[:, None] == g[None, :]) & ((ag[:, None] - ag[None, :]).abs() <= an.get("band", 5))
            loss = loss + an["w"] * masked_supcon(f, v, y, tau, keep=keep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if ema is not None:
            d = min(ema_d, (1 + step) / (10 + step))
            with torch.no_grad():
                for k_, val in model.state_dict().items():
                    if val.dtype.is_floating_point:
                        ema[k_].mul_(d).add_(val, alpha=1 - d)
                    else:
                        ema[k_].copy_(val)
        if (step + 1) % max(1, steps // 4) == 0:
            log(f"  seed {seed} step {step + 1}/{steps} loss={float(loss):.3f} ({time.time() - t0:.0f}s)")
    if ema is not None:
        model.load_state_dict(ema)
    model.eval()
    return model, id_index


def temperature(model, mcfg: dict):
    return model.log_tau.exp().clamp(min=0.01) if mcfg.get("learn_tau") else mcfg.get("tau", 0.07)


def main_loss(model, mcfg: dict, f, v, y, keep=None, mem=None):
    """The cross-modal objective: multi-positive SupCon (with margin / hard-negative / smoothing options and the
    cross-batch memory as extra columns) or the sigmoid loss."""
    if mcfg.get("loss", "supcon") == "siglip":
        return siglip(f, v, y, model.sig_t, model.sig_b)
    tau = temperature(model, mcfg)
    kw = {"margin": float(mcfg.get("nce_margin", 0.0)), "beta": float(mcfg.get("hcl_beta", 0.0)),
          "ls": float(mcfg.get("label_smooth", 0.0))}
    if not any(kw.values()) and keep is None and (mem is None or mem["y"] is None):
        return masked_supcon(f, v, y, tau)  # the default objective, computed exactly as before tailor_v5 D
    kf, kv, yk = f, v, y
    if mem is not None and mem["y"] is not None:
        if keep is not None:
            raise ValueError("train.xbm and train.mixup do not combine")
        kf, kv, yk = torch.cat([f, mem["f"]]), torch.cat([v, mem["v"]]), torch.cat([y, mem["y"]])
    # keep (mixup) is symmetric, so the same mask serves both directions
    return 0.5 * (contrast(f, kv, y, yk, tau, keep, **kw) + contrast(v, kf, y, yk, tau, keep, **kw))


def aux_losses(model, mcfg: dict, f, v, y, xf, xv, tf, tv, fs, vs, sex):
    """Extra loss terms on the batch embeddings (tailor_v5 D); 0 when none is configured."""
    out = 0.0
    tau = temperature(model, mcfg)

    def sym(a, b):
        return 0.5 * (contrast(a, b, y, y, tau) + contrast(b, a, y, y, tau))

    if mcfg.get("w_proxy"):
        out = out + mcfg["w_proxy"] * 0.5 * (model.cls(f, y) + model.cls(v, y))
    if mcfg.get("w_intra"):
        f2, _ = embed(model.face, fs.draw(y))
        v2, _ = embed(model.voice, vs.draw(y))
        out = out + mcfg["w_intra"] * 0.5 * (sym(f, f2) + sym(v, v2))
    rk = mcfg.get("rkd") or {}
    if rk.get("w"):
        with torch.no_grad():
            cf = F.normalize(model.face.centered(xf), dim=-1)
            cv = F.normalize(model.voice.centered(xv), dim=-1)
        tf_, tv_ = (cv, cf) if rk.get("mode", "cross") == "cross" else (cf, cv)
        tt = float(rk.get("t", 0.1))
        out = out + rk["w"] * 0.5 * (relation_kd(f, tf_, y, tau, tt) + relation_kd(v, tv_, y, tau, tt))
    if mcfg.get("w_unif"):
        out = out + mcfg["w_unif"] * 0.5 * (uniformity(f) + uniformity(v))
    if mcfg.get("w_block") and tf is not None:
        tf, tv = tf[: len(y)], tv[: len(y)]
        blk = [sym(tf[:, i], v) for i in range(tf.shape[1])] + [sym(f, tv[:, j]) for j in range(tv.shape[1])]
        out = out + mcfg["w_block"] * torch.stack(blk).mean()
    ga = mcfg.get("gadv") or {}
    if ga.get("w"):
        sx = sex[y].float()
        out = out + sum(F.binary_cross_entropy_with_logits(model.gadv(GradReverse.apply(z, float(ga["w"]))).squeeze(1), sx)
                        for z in (f, v))
    return out
