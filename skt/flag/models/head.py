"""Cross-modal head: two towers into a shared L2-normalised space, cosine similarity = same identity.

Losses (weights in HeadConfig): shared identity classifier over both modalities (CE or AAM),
MSE alignment of paired face/voice embeddings, symmetric InfoNCE, optional gender adversary.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class HeadConfig:
    face_encoders: tuple[str, ...] = ("vggface_fc7",)
    voice_encoders: tuple[str, ...] = ("ecapa_provided",)
    arch: str = "mlp"  # mlp | linear
    p_in: float = 0.8
    hidden: int = 512
    emb_dim: int = 256
    p_hidden: float = 0.3
    block_dropout: float = 0.2  # drop a whole encoder block (training only)
    cls_loss: str = "ce"  # ce | aam | none
    cls_scale: float = 30.0
    aam_margin: float = 0.2
    w_cls: float = 1.0
    w_mse: float = 0.5
    w_nce: float = 0.0
    nce_temp_init: float = 0.07
    w_gender_adv: float = 0.0
    batch_gender_mode: str = "mixed"  # mixed | same | alternate
    p_cross: float = 0.5  # positive face from another row of the same identity
    mix_k: int = 0  # >1: mean of k same-identity inputs as an extra augmentation
    noise_std: float = 0.0
    P: int = 32
    K: int = 4
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-2
    avg_last: int = 5
    seed: int = 0
    # partial encoder fine-tuning: face input = VGG-Face pool5, fc6/fc7 trained (init: organiser
    # weights) with a lower learning rate and an L2-SP pull towards the pretrained weights
    face_finetune: bool = False
    ft_lr: float = 1e-5
    ft_l2sp: float = 1e-3
    ft_dropout: float = 0.0
    device: str = "auto"  # auto | cpu | cuda
    # two-stage schedule (FAME 2026 winner): pretrain on all rows incl. external identities for
    # pretrain_epochs, then fine-tune on the challenge rows only (fresh classifier, towers kept)
    pretrain_epochs: int = 0
    finetune_lr: float = 0.0  # 0 = lr
    extra: dict = field(default_factory=dict, hash=False, compare=False)


class Tower(nn.Module):
    def __init__(self, d_in: int, cfg: HeadConfig):
        super().__init__()
        if cfg.arch == "linear":
            self.net = nn.Sequential(nn.Dropout(cfg.p_in), nn.Linear(d_in, cfg.emb_dim))
        else:
            self.net = nn.Sequential(
                nn.Dropout(cfg.p_in),
                nn.Linear(d_in, cfg.hidden),
                nn.BatchNorm1d(cfg.hidden),
                nn.GELU(),
                nn.Dropout(cfg.p_hidden),
                nn.Linear(cfg.hidden, cfg.emb_dim),
            )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class FinetuneFaceTower(nn.Module):
    """pool5 -> fc6/fc7 (VGG-Face, trainable) -> L2 -> fixed train standardisation -> Tower."""

    def __init__(self, top: nn.Module, mean: torch.Tensor, std: torch.Tensor, cfg: HeadConfig):
        super().__init__()
        self.top = top
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.head = Tower(mean.numel(), cfg)
        self.init = [p.detach().clone() for p in top.parameters()]
        self.dropout = cfg.ft_dropout

    def features(self, pool5):
        z = F.normalize(self.top(pool5, dropout=self.dropout), dim=1)
        return (z - self.mean) / self.std

    def forward(self, pool5):
        return self.head(self.features(pool5))

    def l2sp(self) -> torch.Tensor:
        return sum(
            ((p - p0.to(p.device)) ** 2).sum()
            for p, p0 in zip(self.top.parameters(), self.init, strict=False)
        )


class CrossModalHead(nn.Module):
    def __init__(self, d_face: int, d_voice: int, n_class: int, cfg: HeadConfig, face_module=None):
        super().__init__()
        self.cfg = cfg
        self.face = face_module if face_module is not None else Tower(d_face, cfg)
        self.voice = Tower(d_voice, cfg)
        self.proxies = nn.Parameter(torch.randn(n_class, cfg.emb_dim) * 0.01)
        self.log_temp = nn.Parameter(
            torch.tensor(float(torch.log(torch.tensor(cfg.nce_temp_init))))
        )
        self.gender = nn.Linear(cfg.emb_dim, 1)

    def cls_logits(self, z, labels):
        cos = z @ F.normalize(self.proxies, dim=1).t()
        if self.cfg.cls_loss == "aam":
            theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
            target = torch.cos(theta + self.cfg.aam_margin)
            onehot = F.one_hot(labels, cos.shape[1]).bool()
            cos = torch.where(onehot, target, cos)
        return self.cfg.cls_scale * cos

    def loss(self, xf, xv, labels, gender=None):
        cfg = self.cfg
        zf, zv = self.face(xf), self.voice(xv)
        out = {}
        total = torch.zeros((), device=xf.device)
        if cfg.cls_loss != "none" and cfg.w_cls:
            lc = F.cross_entropy(self.cls_logits(zf, labels), labels) + F.cross_entropy(
                self.cls_logits(zv, labels), labels
            )
            out["cls"] = lc
            total = total + cfg.w_cls * lc
        if cfg.w_mse:
            lm = ((zf - zv) ** 2).sum(1).mean()
            out["mse"] = lm
            total = total + cfg.w_mse * lm
        if cfg.w_nce:
            logits = zf @ zv.t() / self.log_temp.exp()
            same = labels[:, None] == labels[None, :]
            # multi-positive InfoNCE: every same-identity pair in the batch is a positive
            logp_f = logits.log_softmax(1)
            logp_v = logits.t().log_softmax(1)
            pos = same.float() / same.float().sum(1, keepdim=True)
            ln = -(pos * logp_f).sum(1).mean() - (pos * logp_v).sum(1).mean()
            out["nce"] = ln
            total = total + cfg.w_nce * ln
        if cfg.w_gender_adv and gender is not None:
            g = torch.cat([zf, zv])
            tgt = torch.cat([gender, gender]).float()
            la = F.binary_cross_entropy_with_logits(
                self.gender(GradReverse.apply(g, 1.0)).squeeze(1), tgt
            )
            out["gadv"] = la
            total = total + cfg.w_gender_adv * la
        if isinstance(self.face, FinetuneFaceTower) and cfg.ft_l2sp:
            reg = self.face.l2sp()
            out["l2sp"] = reg
            total = total + cfg.ft_l2sp * reg
        out["total"] = total
        return out
