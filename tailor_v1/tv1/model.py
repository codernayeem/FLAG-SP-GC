"""Projection towers into a shared space + a shared identity classifier (AAM softmax)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Center(nn.Module):
    """Per encoder block: undo the 1/sqrt(k) scale, subtract the TRAINING mean, L2, rescale.
    blocks: list of (start, end); means: list of tensors; columns after the last block pass through.
    nap_k > 0 (tailor_v5): per block, a fixed nuisance subspace p_i (d x nap_k, orthonormal, from TRAINING rows) is
    projected out after centering (nuisance attribute projection); zero buffers = no-op until they are filled."""

    def __init__(self, blocks: list[tuple[int, int]], means: list[torch.Tensor], nap_k: int = 0):
        super().__init__()
        self.blocks = blocks
        self.k = len(blocks)
        self.nap_k = nap_k
        for i, m in enumerate(means):
            self.register_buffer(f"m{i}", m.float())
            if nap_k:
                self.register_buffer(f"p{i}", torch.zeros(m.numel(), nap_k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = math.sqrt(self.k)
        parts = []
        for i, (a, b) in enumerate(self.blocks):
            y = x[:, a:b] * r - getattr(self, f"m{i}")
            if self.nap_k:
                p = getattr(self, f"p{i}")
                y = y - (y @ p) @ p.T
            parts.append(F.normalize(y, dim=-1) / r)
        end = self.blocks[-1][1]
        if end < x.shape[1]:
            parts.append(x[:, end:])
        return torch.cat(parts, dim=1)


class Tower(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, p_in: float, hidden: int = 0, p_hidden: float = 0.2,
                 center: nn.Module | None = None):
        super().__init__()
        layers: list[nn.Module] = ([center] if center is not None else []) + [nn.Dropout(p_in)]
        if hidden:
            layers += [nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(p_hidden)]
            in_dim = hidden
        layers.append(nn.Linear(in_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class AAM(nn.Module):
    """Additive angular margin softmax with class weights shared by both modalities."""

    def __init__(self, dim: int, n_classes: int, margin: float, scale: float):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.m, self.s = margin, scale

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cos = z @ F.normalize(self.w, dim=-1).T
        if self.m:
            theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
            target = torch.cos(theta + self.m)
            cos = cos.scatter(1, y[:, None], target.gather(1, y[:, None]))
        return F.cross_entropy(self.s * cos, y)


def info_nce(f: torch.Tensor, v: torch.Tensor, tau: float, same: torch.Tensor | None = None) -> torch.Tensor:
    """Symmetric InfoNCE; row i of f and v share an identity, all identities in the batch distinct.
    same: optional (B, B) bool mask; negatives outside it are removed (e.g. same-gender negatives only)."""
    logits = f @ v.T / tau
    if same is not None:
        logits = logits.masked_fill(~same, float("-inf"))
    y = torch.arange(len(f), device=f.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def supcon(f: torch.Tensor, v: torch.Tensor, y: torch.Tensor, tau: float) -> torch.Tensor:
    """Bidirectional multi-positive supervised contrastive loss between faces and voices:
    every voice of the same identity in the batch is a positive for a face, and vice versa."""
    logits = f @ v.T / tau
    pos = (y[:, None] == y[None, :]).float()

    def one(lg, p):
        logp = lg - torch.logsumexp(lg, dim=1, keepdim=True)
        return -((logp * p).sum(1) / p.sum(1)).mean()

    return 0.5 * (one(logits, pos) + one(logits.T, pos.T))


class Model(nn.Module):
    def __init__(self, face_dim: int, voice_dim: int, n_classes: int, cfg: dict, centers=(None, None)):
        super().__init__()
        d = cfg.get("dim", 256)
        ph = cfg.get("p_hidden", 0.2)
        self.face = Tower(face_dim, d, cfg.get("p_in", 0.5), cfg.get("hidden", 0), ph, centers[0])
        self.voice = Tower(voice_dim, d, cfg.get("p_in_voice", cfg.get("p_in", 0.5)), cfg.get("hidden", 0), ph, centers[1])
        self.cls = AAM(d, n_classes, cfg.get("margin", 0.2), cfg.get("scale", 30.0))
        self.tau = cfg.get("tau", 0.07)
        self.w_cls = cfg.get("w_cls", 1.0)
        self.w_nce = cfg.get("w_nce", 1.0)
        self.w_nce_sg = cfg.get("w_nce_sg", 0.0)
        self.w_supcon = cfg.get("w_supcon", 0.0)

    def loss(self, xf, xv, y, sex=None):
        f, v = self.face(xf), self.voice(xv)
        out = {}
        total = 0.0
        if self.w_cls:
            out["cls"] = self.cls(f, y) + self.cls(v, y)
            total = total + self.w_cls * out["cls"]
        if self.w_nce:
            out["nce"] = info_nce(f, v, self.tau)
            total = total + self.w_nce * out["nce"]
        if self.w_supcon:
            out["supcon"] = supcon(f, v, y, self.tau)
            total = total + self.w_supcon * out["supcon"]
        if self.w_nce_sg:
            g = sex[y]
            out["nce_sg"] = info_nce(f, v, self.tau, g[:, None] == g[None, :])
            total = total + self.w_nce_sg * out["nce_sg"]
        out["total"] = total
        return out


def cosine_schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))
