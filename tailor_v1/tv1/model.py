"""Projection towers into a shared space + a shared identity classifier (AAM softmax)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Tower(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, p_in: float, hidden: int = 0, p_hidden: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = [nn.Dropout(p_in)]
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


def info_nce(f: torch.Tensor, v: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE; row i of f and v share an identity, all identities in the batch distinct."""
    logits = f @ v.T / tau
    y = torch.arange(len(f), device=f.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


class Model(nn.Module):
    def __init__(self, face_dim: int, voice_dim: int, n_classes: int, cfg: dict):
        super().__init__()
        d = cfg.get("dim", 256)
        self.face = Tower(face_dim, d, cfg.get("p_in", 0.5), cfg.get("hidden", 0))
        self.voice = Tower(voice_dim, d, cfg.get("p_in_voice", cfg.get("p_in", 0.5)), cfg.get("hidden", 0))
        self.cls = AAM(d, n_classes, cfg.get("margin", 0.2), cfg.get("scale", 30.0))
        self.tau = cfg.get("tau", 0.07)
        self.w_cls = cfg.get("w_cls", 1.0)
        self.w_nce = cfg.get("w_nce", 1.0)

    def loss(self, xf, xv, y):
        f, v = self.face(xf), self.voice(xv)
        out = {}
        total = 0.0
        if self.w_cls:
            out["cls"] = self.cls(f, y) + self.cls(v, y)
            total = total + self.w_cls * out["cls"]
        if self.w_nce:
            out["nce"] = info_nce(f, v, self.tau)
            total = total + self.w_nce * out["nce"]
        out["total"] = total
        return out


def cosine_schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))
