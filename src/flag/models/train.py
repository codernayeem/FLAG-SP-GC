"""Training loop for CrossModalHead on cached features, plus the validation/prediction adapter."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from flag.models.bank import Standardiser
from flag.models.head import CrossModalHead, FinetuneFaceTower, HeadConfig


def resolve_device(cfg: HeadConfig) -> torch.device:
    """CPU, or a GPU chosen by process id so parallel fold workers spread over all GPUs
    (a fine-tuning worker needs ~4.7 GB: fc6 alone is 100M parameters plus Adam state)."""
    if cfg.device == "cuda" or (cfg.device == "auto" and torch.cuda.is_available()):
        import os

        return torch.device(f"cuda:{os.getpid() % max(torch.cuda.device_count(), 1)}")
    return torch.device("cpu")


def vggface_top():
    """VGG-Face fc6/fc7 with the organiser weights (downloaded once into the feature root)."""
    import urllib.request

    from flag.features import cache
    from flag.features.vggface import WEIGHTS_URL, load_vggface

    path = cache.feature_root() / "_weights" / "vgg_face_weights.h5"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    _, top = load_vggface(str(path))
    return top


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
        dev = next(self.model.parameters()).device
        out = []
        for i in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[i : i + 2048], dtype=np.float32))
            out.append(tower(xb.to(dev)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.cfg.emb_dim), np.float32)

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
    is_ext = (
        train.split.astype(str).str.startswith("ext_").to_numpy()
        if "split" in train
        else np.zeros(len(train), bool)
    )
    if not cfg.pretrain_epochs or not is_ext.any() or is_ext.all():
        return _fit_stage(train, cfg)
    if cfg.face_finetune:
        raise ValueError("pretrain_epochs with face_finetune is not supported")
    pre = _fit_stage(train, replace(cfg, epochs=cfg.pretrain_epochs, pretrain_epochs=0))
    ft = replace(cfg, pretrain_epochs=0, lr=cfg.finetune_lr or cfg.lr)
    return _fit_stage(train[~is_ext], ft, init=pre)


def _fit_stage(
    train: pd.DataFrame, cfg: HeadConfig, init: TrainedHead | None = None
) -> TrainedHead:
    """One training run. init: a pretrained head whose standardisers and towers are reused
    (the classifier is new, since the identity set changes)."""
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    train = train.reset_index(drop=True)
    dev = resolve_device(cfg)
    if init is not None:
        fs, vs = init.face_std, init.voice_std
    elif cfg.face_finetune:
        fs = Standardiser(["vggface_pool5"], passthrough=True).fit(train.face_sha1)
        vs = Standardiser(list(cfg.voice_encoders)).fit(train.voice_sha1)
    else:
        fs = Standardiser(list(cfg.face_encoders)).fit(train.face_sha1)
        vs = Standardiser(list(cfg.voice_encoders)).fit(train.voice_sha1)
    xf = torch.from_numpy(fs.transform(train.face_sha1)).to(dev)
    xv = torch.from_numpy(vs.transform(train.voice_sha1)).to(dev)
    labels = torch.from_numpy(pd.factorize(train.identity, sort=True)[0].astype(np.int64)).to(dev)
    gender = torch.from_numpy((train.gender == "m").to_numpy().astype(np.int64)).to(dev)
    n_class = int(labels.max()) + 1
    face_module = None
    if cfg.face_finetune:
        top = vggface_top().to(dev).eval()
        with torch.no_grad():  # train statistics of the initial (organiser) fc7, fixed afterwards
            uniq = np.unique(train.face_sha1.to_numpy())
            p5 = torch.from_numpy(fs.transform(uniq)).to(dev)
            z = torch.cat(
                [F.normalize(top(p5[i : i + 512]), dim=1) for i in range(0, len(p5), 512)]
            )
            mean, std = z.mean(0), z.std(0) + 1e-6
        face_module = FinetuneFaceTower(top, mean, std, cfg)
    model = CrossModalHead(xf.shape[1], xv.shape[1], n_class, cfg, face_module).to(dev)
    if init is not None:
        for part in ("face", "voice", "gender"):
            getattr(model, part).load_state_dict(getattr(init.model, part).state_dict())
    if cfg.face_finetune:
        enc_params = list(model.face.top.parameters())
        enc_ids = {id(p) for p in enc_params}
        rest = [p for p in model.parameters() if id(p) not in enc_ids]
        opt = torch.optim.AdamW(
            [
                {"params": rest, "lr": cfg.lr},
                {"params": enc_params, "lr": cfg.ft_lr, "weight_decay": 0.0},
            ],
            weight_decay=cfg.weight_decay,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(train) // (cfg.P * cfg.K))
    total = max(1, steps_per_epoch * cfg.epochs)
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
                drop = torch.from_numpy(rng.random(len(x)) < cfg.block_dropout).to(x.device)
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
    if isinstance(model.face, FinetuneFaceTower):
        model.face.init = []  # drop the pretrained copy (L2-SP anchor) from the trained model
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
