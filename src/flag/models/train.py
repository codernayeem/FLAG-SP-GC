"""Training loop for CrossModalHead on cached features, plus the validation/prediction adapter."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from flag.models.bank import Standardiser
from flag.models.head import CrossModalHead, HeadConfig


@dataclass
class TrainedHead:
    cfg: HeadConfig
    model: CrossModalHead
    face_std: Standardiser
    voice_std: Standardiser

    def _parts(self, modality: str):
        if modality == "face":
            return self.face_std, self.model.face
        if modality == "voice":
            return self.voice_std, self.model.voice
        raise ValueError(f"modality must be 'face' or 'voice', got {modality!r}")

    def inputs(self, modality: str, sha1s) -> np.ndarray:
        """Standardised tower inputs (train statistics), one row per sha1."""
        return self._parts(modality)[0].transform(np.asarray(sha1s))

    @torch.no_grad()
    def embed_inputs(self, modality: str, x: np.ndarray) -> np.ndarray:
        """Joint-space embeddings (L2-normalised) of already standardised inputs."""
        self.model.eval()
        tower = self._parts(modality)[1]
        return tower(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).numpy()

    def embed(self, modality: str, sha1s) -> np.ndarray:
        uniq, inv = np.unique(np.asarray(sha1s), return_inverse=True)
        return self.embed_inputs(modality, self.inputs(modality, uniq))[inv]

    def similarity(self, face_sha1s, voice_sha1s) -> np.ndarray:
        return (self.embed("face", face_sha1s) * self.embed("voice", voice_sha1s)).sum(1)


def _batches(rows: pd.DataFrame, cfg: HeadConfig, rng: np.random.Generator, n_steps: int):
    by_id = rows.groupby("identity").indices
    ids = np.array(sorted(by_id))
    id_gender = (
        rows.drop_duplicates("identity").set_index("identity").gender.reindex(ids).to_numpy()
    )
    for step in range(n_steps):
        pool = ids
        if cfg.batch_gender_mode == "same" or (cfg.batch_gender_mode == "alternate" and step % 2):
            g = rng.choice(["m", "f"])
            pool = ids[id_gender == g]
        pick = rng.choice(pool, min(cfg.P, len(pool)), replace=False)
        idx = np.concatenate(
            [rng.choice(by_id[i], cfg.K, replace=len(by_id[i]) < cfg.K) for i in pick]
        )
        yield idx, by_id


def fit_head(train: pd.DataFrame, cfg: HeadConfig) -> TrainedHead:
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    train = train.reset_index(drop=True)
    fs = Standardiser(list(cfg.face_encoders)).fit(train.face_sha1)
    vs = Standardiser(list(cfg.voice_encoders)).fit(train.voice_sha1)
    xf = torch.from_numpy(fs.transform(train.face_sha1))
    xv = torch.from_numpy(vs.transform(train.voice_sha1))
    labels = torch.from_numpy(pd.factorize(train.identity, sort=True)[0].astype(np.int64))
    gender = torch.from_numpy((train.gender == "m").to_numpy().astype(np.int64))
    n_class = int(labels.max()) + 1
    model = CrossModalHead(xf.shape[1], xv.shape[1], n_class, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(train) // (cfg.P * cfg.K))
    total = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    face_blocks = np.cumsum([0] + fs.dims)
    voice_blocks = np.cumsum([0] + vs.dims)
    snapshots = []

    def augment(x, blocks):
        x = x.clone()
        if cfg.noise_std:
            x = x + cfg.noise_std * torch.randn_like(x)
        if cfg.block_dropout and len(blocks) > 2:
            for b in range(len(blocks) - 1):
                drop = torch.from_numpy(rng.random(len(x)) < cfg.block_dropout)
                x[drop, blocks[b] : blocks[b + 1]] = 0.0
        return x

    for epoch in range(cfg.epochs):
        model.train()
        for idx, by_id in _batches(train, cfg, rng, steps_per_epoch):
            vidx = idx
            fidx = idx.copy()
            if cfg.p_cross:
                cross = rng.random(len(idx)) < cfg.p_cross
                ids = train.identity.to_numpy()[idx]
                fidx[cross] = [rng.choice(by_id[i]) for i in ids[cross]]
            bf, bv = xf[fidx], xv[vidx]
            if cfg.mix_k > 1:
                ids = train.identity.to_numpy()[idx]
                for j in np.flatnonzero(rng.random(len(idx)) < 0.5):
                    bf[j] = xf[rng.choice(by_id[ids[j]], cfg.mix_k)].mean(0)
                    bv[j] = xv[rng.choice(by_id[ids[j]], cfg.mix_k)].mean(0)
            bf = augment(bf, face_blocks)
            bv = augment(bv, voice_blocks)
            losses = model.loss(bf, bv, labels[idx], gender[idx])
            opt.zero_grad()
            losses["total"].backward()
            opt.step()
            sched.step()
        if epoch >= cfg.epochs - cfg.avg_last:
            snapshots.append(copy.deepcopy(model.state_dict()))
    if snapshots:
        avg = {
            k: torch.stack([s[k].float() for s in snapshots]).mean(0).to(snapshots[-1][k].dtype)
            for k in snapshots[-1]
        }
        model.load_state_dict(avg)
    model.eval()
    return TrainedHead(cfg, model, fs, vs)


@dataclass(frozen=True)
class HeadSystem:
    """Adapter for flag.validation.evaluate: fit on train rows, score lists by file sha1."""

    cfg: HeadConfig
    threads: int = 2

    def fit(self, train: pd.DataFrame):
        torch.set_num_threads(self.threads)
        head = fit_head(train, self.cfg)

        def score(pairs: pd.DataFrame) -> np.ndarray:
            return head.similarity(pairs.face_sha1.to_numpy(), pairs.voice_sha1.to_numpy())

        return score
