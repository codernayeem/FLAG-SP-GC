"""tailor_v5 D: fusion towers and loss options of the head trainer (CPU, synthetic tensors)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from tv1.model import BlockMix, Center, FusionTower, GradReverse, Model  # noqa: E402
from tv2.train import (  # noqa: E402
    contrast,
    masked_supcon,
    mix_identities,
    relation_kd,
    siglip,
    uniformity,
)

BLOCKS = [(0, 6), (6, 10), (10, 18)]
IN = 20  # 18 encoder columns + 2 attribute columns


def center():
    return Center(BLOCKS, [torch.zeros(b - a) for a, b in BLOCKS])


def batch(n=12, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = F.normalize(torch.randn(n, d, generator=g), dim=-1)
    v = F.normalize(torch.randn(n, d, generator=g), dim=-1)
    y = torch.tensor([0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9])[:n]
    return f, v, y


def test_contrast_defaults_equal_masked_supcon():
    f, v, y = batch()
    sym = 0.5 * (contrast(f, v, y, y, 0.07) + contrast(v, f, y, y, 0.07))
    assert torch.allclose(sym, masked_supcon(f, v, y, 0.07), atol=1e-6)
    keep = torch.rand(len(y), len(y), generator=torch.Generator().manual_seed(1)) > 0.3
    keep = keep & keep.T
    sym = 0.5 * (contrast(f, v, y, y, 0.07, keep) + contrast(v, f, y, y, 0.07, keep))
    assert torch.allclose(sym, masked_supcon(f, v, y, 0.07, keep=keep), atol=1e-6)


def test_contrast_options_move_the_loss_the_right_way():
    f, v, y = batch()
    base = contrast(f, v, y, y, 0.1)
    assert contrast(f, v, y, y, 0.1, margin=0.2) > base
    assert torch.isfinite(contrast(f, v, y, y, 0.1, beta=1.0))
    assert torch.allclose(contrast(f, v, y, y, 0.1, beta=1e-9), base, atol=1e-5)
    assert torch.isfinite(contrast(f, v, y, y, 0.1, ls=0.1))
    # extra memory columns: more negatives, never a NaN
    mf, _, my = batch(seed=3)
    assert torch.isfinite(contrast(f, torch.cat([v, mf]), y, torch.cat([y, my + 100]), 0.1))


def test_aux_losses_are_finite_and_teacher_is_fixed():
    f, v, y = batch()
    f.requires_grad_(True)
    t = F.normalize(torch.randn(len(y), 5), dim=-1).requires_grad_(True)
    loss = relation_kd(f, t, y, 0.07, 0.1) + uniformity(f) + siglip(f, v, y, torch.tensor(2.3), torch.tensor(-10.0))
    loss.backward()
    assert torch.isfinite(loss) and f.grad is not None
    x = torch.randn(4, 3, requires_grad=True)
    GradReverse.apply(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.5))


def test_mix_identities_masks_parents():
    torch.manual_seed(0)
    xf, xv = torch.randn(10, IN), torch.randn(10, IN)
    y = torch.arange(10)
    xf2, xv2, y2, keep = mix_identities(xf, xv, y, n_ids=50, frac=0.5, alpha=0.4)
    m = len(y2) - 10
    assert m > 0 and xf2.shape == (10 + m, IN) and (y2[10:] >= 50).all()
    assert torch.equal(keep, keep.T)
    assert keep[:10, :10].sum() == 90  # originals: every other original is a negative
    for i in range(10, 10 + m):
        assert int((~keep[i, :10]).sum()) == 2  # exactly its two parents dropped


def test_blockmix_identity_in_eval_and_keeps_one_block():
    mix = BlockMix(BLOCKS, IN, drop=0.9, gate=True)
    x = torch.randn(64, IN)
    mix.eval()
    assert torch.allclose(mix(x), x)
    mix.train()
    out = mix(x)
    kept = torch.stack([(out[:, a:b] != 0).any(1) for a, b in BLOCKS], 1)
    assert kept.any(1).all()
    assert torch.allclose(out[:, 18:], x[:, 18:])  # attribute columns untouched


@pytest.mark.parametrize("cfg", [
    {},
    {"block_drop": 0.2},
    {"block_gate": True},
    {"adapter": 64},
    {"fusion": "late"},
    {"fusion": "gated"},
    {"fusion": "attn"},
    {"learn_tau": True, "loss": "siglip", "gadv": {"w": 0.1}},
])
def test_model_options_build_run_and_reload(cfg):
    torch.manual_seed(0)
    full = {"dim": 16, "p_in": 0.5, "tau": 0.05, **cfg}
    m = Model(IN, IN, 7, {**full, "w_cls": 0.0}, (center(), center()))
    m.eval()
    x = torch.randn(5, IN)
    z = m.face(x)
    assert z.shape == (5, 16) and torch.allclose(z.norm(dim=1), torch.ones(5), atol=1e-5)
    assert m.face.out_dim == 16 and m.face.centered(x).shape == (5, IN)
    m2 = Model(IN, IN, 7, {**full, "w_cls": 0.0}, (center(), center()))
    m2.load_state_dict(m.state_dict())
    m2.eval()
    assert torch.allclose(m2.voice(x), m.voice(x), atol=1e-6)
    if cfg.get("fusion"):
        assert isinstance(m.face, FusionTower)
        zf, t = m.face.fuse(x)
        assert t.shape == (5, len(BLOCKS) + 1, 16)


def test_default_model_has_no_new_parameters():
    m = Model(IN, IN, 7, {"dim": 16, "w_cls": 0.0}, (center(), center()))
    keys = set(m.state_dict())
    assert not any(k.startswith(("log_tau", "sig_", "gadv")) or "adapter" in k or "gate" in k for k in keys)
    assert "face.net.2.weight" in keys  # Center (buffers m*), Dropout, Linear: the layout of old checkpoints
