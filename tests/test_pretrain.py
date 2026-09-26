import numpy as np
import pytest
import torch
from flag.features import cache
from flag.models import bank
from flag.models import train as train_mod
from flag.models.head import HeadConfig

from tests.test_finetune import _world


def _with_external(tmp_path, monkeypatch):
    df = _world(tmp_path, monkeypatch)
    # ids 0-5 play the challenge identities, 6-11 the external ones
    df["split"] = np.where(df.identity.str[2:].astype(int) < 6, "train", "ext_vox2test")
    rng = np.random.default_rng(1)
    face = rng.normal(size=(len(df), 16)).astype(np.float32)
    cache.write("fc", df[["face_sha1"]].rename(columns={"face_sha1": "sha1"}).assign(path="x"), face, {})
    bank._load.cache_clear()
    return df


def _cfg(**kw):
    base = dict(
        face_encoders=("fc",), voice_encoders=("vox",), arch="linear", p_in=0.0, emb_dim=8,
        epochs=2, P=4, K=2, avg_last=0, device="cpu",
    )
    return HeadConfig(**{**base, **kw})


def test_pretrain_then_finetune_uses_challenge_classes_only(tmp_path, monkeypatch):
    df = _with_external(tmp_path, monkeypatch)
    seen = []
    real = train_mod._fit_stage

    def spy(train, cfg, init=None):
        seen.append((sorted(train.identity.unique()), init is not None, cfg.epochs, cfg.lr))
        return real(train, cfg, init)

    monkeypatch.setattr(train_mod, "_fit_stage", spy)
    head = train_mod.fit_head(df, _cfg(pretrain_epochs=3, finetune_lr=1e-4))
    assert len(seen) == 2
    pre_ids, pre_init, pre_epochs, _ = seen[0]
    ft_ids, ft_init, ft_epochs, ft_lr = seen[1]
    assert len(pre_ids) == 12 and not pre_init and pre_epochs == 3
    assert ft_ids == [f"id{i}" for i in range(6)] and ft_init and ft_epochs == 2
    assert ft_lr == pytest.approx(1e-4)
    assert head.model.proxies.shape[0] == 6
    s = head.similarity(df.face_sha1.to_numpy()[:5], df.voice_sha1.to_numpy()[:5])
    assert np.isfinite(s).all()


def test_finetune_starts_from_pretrained_towers(tmp_path, monkeypatch):
    df = _with_external(tmp_path, monkeypatch)
    pre = train_mod._fit_stage(df, _cfg(epochs=1))
    ft = train_mod._fit_stage(df[df.split == "train"], _cfg(epochs=0), init=pre)
    for a, b in zip(pre.model.voice.parameters(), ft.model.voice.parameters(), strict=True):
        assert torch.equal(a, b)
    assert ft.face_std is pre.face_std


def test_no_pretrain_without_external_rows(tmp_path, monkeypatch):
    df = _with_external(tmp_path, monkeypatch)
    calls = []
    real = train_mod._fit_stage
    monkeypatch.setattr(
        train_mod, "_fit_stage", lambda t, c, init=None: calls.append(1) or real(t, c, init)
    )
    train_mod.fit_head(df[df.split == "train"], _cfg(pretrain_epochs=3))
    assert len(calls) == 1
