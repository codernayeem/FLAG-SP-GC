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


class BlockMix(nn.Module):
    """(tailor_v5 D) Encoder-level fusion weights, after the Center. Columns after the last block (attributes) keep
    weight 1. drop: in training each encoder block is zeroed with probability p (at least one kept; kept blocks
    rescaled by k / kept, like dropout); gate: learnable per-block weights k * softmax(g), equal at init."""

    def __init__(self, blocks: list[tuple[int, int]], in_dim: int, drop: float = 0.0, gate: bool = False):
        super().__init__()
        self.k, self.drop = len(blocks), drop
        idx = torch.full((in_dim,), len(blocks), dtype=torch.long)
        for i, (a, b) in enumerate(blocks):
            idx[a:b] = i
        self.register_buffer("idx", idx, persistent=False)
        self.gate = nn.Parameter(torch.zeros(len(blocks))) if gate else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.ones(x.shape[0], self.k, device=x.device)
        if self.gate is not None:
            w = w * (self.k * torch.softmax(self.gate, 0))[None, :]
        if self.training and self.drop > 0:
            keep = torch.rand(x.shape[0], self.k, device=x.device) >= self.drop
            none = ~keep.any(1)
            keep[none, torch.randint(self.k, (int(none.sum()),), device=x.device)] = True
            w = w * keep * (self.k / keep.sum(1, keepdim=True))
        w = torch.cat([w, torch.ones(x.shape[0], 1, device=x.device)], 1)
        return x * w[:, self.idx]


class Tower(nn.Module):
    """adapter: h > 0 (tailor_v5 D) adds a residual MLP (out -> h -> out, last layer zero-initialised) after the
    projection, so training starts from the linear tower."""

    def __init__(self, in_dim: int, out_dim: int, p_in: float, hidden: int = 0, p_hidden: float = 0.2,
                 center: nn.Module | None = None, mix: nn.Module | None = None, adapter: int = 0):
        super().__init__()
        self.out_dim = out_dim
        layers: list[nn.Module] = ([center] if center is not None else []) + ([mix] if mix is not None else [])
        layers.append(nn.Dropout(p_in))
        if hidden:
            layers += [nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(p_hidden)]
            in_dim = hidden
        layers.append(nn.Linear(in_dim, out_dim))
        self.net = nn.Sequential(*layers)
        self.adapter = None
        if adapter:
            self.adapter = nn.Sequential(nn.LayerNorm(out_dim), nn.Linear(out_dim, adapter), nn.GELU(),
                                         nn.Dropout(p_hidden), nn.Linear(adapter, out_dim))
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def centered(self, x: torch.Tensor) -> torch.Tensor:
        """The input after the Center (no dropout): fixed per-block L2 features, for structure targets."""
        c = self.net[0]
        return c(x) if isinstance(c, Center) else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        if self.adapter is not None:
            z = z + self.adapter(z)
        return F.normalize(z, dim=-1)


class FusionTower(nn.Module):
    """(tailor_v5 D) One linear projection per encoder block (after the Center and input dropout), then fused:
      late   mean of the L2-normalised block projections (late fusion: every encoder votes equally)
      gated  softmax gate over the blocks, computed per sample from the whole input (input-dependent fusion)
      attn   one pre-norm transformer layer over the block tokens (+ learned block embedding), mean pooled, linear
    Columns after the last block (attributes) form one more block. fuse(x) -> (fused, block tokens (B, k, d))."""

    def __init__(self, in_dim: int, out_dim: int, p_in: float, center: nn.Module, mode: str, p_hidden: float = 0.1):
        super().__init__()
        if mode not in ("late", "gated", "attn"):
            raise ValueError(f"unknown fusion {mode}")
        self.out_dim, self.mode = out_dim, mode
        self.center, self.drop = center, nn.Dropout(p_in)
        blocks = list(center.blocks)
        if blocks[-1][1] < in_dim:
            blocks.append((blocks[-1][1], in_dim))
        self.blocks = blocks
        k = len(blocks)
        self.proj = nn.ModuleList(nn.Linear(b - a, out_dim) for a, b in blocks)
        if mode == "gated":
            self.gate = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Linear(128, k))
        if mode == "attn":
            self.pos = nn.Parameter(torch.zeros(k, out_dim))
            self.enc = nn.TransformerEncoderLayer(out_dim, 4, 2 * out_dim, dropout=p_hidden, batch_first=True,
                                                  norm_first=True)
            self.out = nn.Linear(out_dim, out_dim)

    def centered(self, x: torch.Tensor) -> torch.Tensor:
        return self.center(x)

    def fuse(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(self.center(x))
        t = torch.stack([p(x[:, a:b]) for p, (a, b) in zip(self.proj, self.blocks, strict=True)], 1)
        if self.mode == "late":
            z = F.normalize(t, dim=-1).mean(1)
        elif self.mode == "gated":
            z = (torch.softmax(self.gate(x), -1)[..., None] * t).sum(1)
        else:
            z = self.out(self.enc(t + self.pos).mean(1))
        return z, t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.fuse(x)[0], dim=-1)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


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
        self.face = make_tower(face_dim, d, cfg.get("p_in", 0.5), cfg, centers[0])
        self.voice = make_tower(voice_dim, d, cfg.get("p_in_voice", cfg.get("p_in", 0.5)), cfg, centers[1])
        # (tailor_v5 D) extra parameters, created only when their option is on (old checkpoints load unchanged)
        if cfg.get("learn_tau"):
            self.log_tau = nn.Parameter(torch.tensor(math.log(cfg.get("tau", 0.07))))
        if cfg.get("loss") == "siglip":
            self.sig_t = nn.Parameter(torch.tensor(math.log(10.0)))
            self.sig_b = nn.Parameter(torch.tensor(-10.0))
        if cfg.get("gadv"):
            self.gadv = nn.Linear(d, 1)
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


def make_tower(in_dim: int, d: int, p_in: float, cfg: dict, center: nn.Module | None) -> nn.Module:
    """Tower from the model config: fusion concat (default; optional block_drop / block_gate / adapter) or one of the
    FusionTower modes (needs the Center, ignores hidden)."""
    ph = cfg.get("p_hidden", 0.2)
    fusion = cfg.get("fusion", "concat")
    if fusion != "concat":
        if center is None:
            raise ValueError("fusion towers need model.center")
        return FusionTower(in_dim, d, p_in, center, fusion, cfg.get("p_fusion", 0.1))
    mix = None
    if center is not None and (cfg.get("block_drop") or cfg.get("block_gate")):
        mix = BlockMix(center.blocks, in_dim, float(cfg.get("block_drop", 0.0)), bool(cfg.get("block_gate", False)))
    return Tower(in_dim, d, p_in, cfg.get("hidden", 0), ph, center, mix, int(cfg.get("adapter", 0)))


def cosine_schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))
