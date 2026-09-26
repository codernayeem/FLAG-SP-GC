import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from flag.features import cache
from flag.models import bank
from flag.models import train as train_mod
from flag.models.head import FinetuneFaceTower, HeadConfig


class TinyTop(nn.Module):
    def __init__(self, d_in=20, d_out=16):
        super().__init__()
        self.fc6 = nn.Linear(d_in, 32)
        self.fc7 = nn.Linear(32, d_out)

    def forward(self, x, dropout=0.0):
        return F.relu(self.fc7(F.relu(self.fc6(x.flatten(1)))))


def _world(tmp_path, monkeypatch, n_ids=12, per_id=10):
    monkeypatch.setenv("FLAG_FEATURES", str(tmp_path))
    bank._load.cache_clear()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_ids):
        for j in range(per_id):
            rows.append(
                {
                    "identity": f"id{i}",
                    "gender": "m" if i % 2 else "f",
                    "face_sha1": f"f{i}_{j}",
                    "voice_sha1": f"v{i}_{j}",
                }
            )
    df = pd.DataFrame(rows)
    centers = rng.normal(size=(n_ids, 20))
    p5 = np.abs(
        np.stack(
            [centers[int(r.identity[2:])] + 0.3 * rng.normal(size=20) for r in df.itertuples()]
        )
    )
    vo = np.stack(
        [centers[int(r.identity[2:]), :8] + 0.3 * rng.normal(size=8) for r in df.itertuples()]
    )
    cache.write(
        "vggface_pool5",
        pd.DataFrame({"sha1": df.face_sha1, "path": "x"}),
        p5.astype(np.float32),
        {},
    )
    cache.write(
        "vox", pd.DataFrame({"sha1": df.voice_sha1, "path": "x"}), vo.astype(np.float32), {}
    )
    monkeypatch.setattr(train_mod, "vggface_top", lambda: TinyTop())
    return df


def test_finetune_trains_encoder_layers_and_scores(tmp_path, monkeypatch):
    df = _world(tmp_path, monkeypatch)
    cfg = HeadConfig(
        voice_encoders=("vox",),
        face_finetune=True,
        arch="linear",
        p_in=0.1,
        emb_dim=8,
        epochs=4,
        P=6,
        K=4,
        ft_lr=1e-2,
        device="cpu",
        avg_last=1,
    )
    torch.manual_seed(0)
    before = TinyTop()
    torch.manual_seed(0)
    head = train_mod.fit_head(df, cfg)
    assert isinstance(head.model.face, FinetuneFaceTower)
    assert not torch.allclose(head.model.face.top.fc6.weight, before.fc6.weight)
    sims = head.similarity(df.face_sha1[:5], df.voice_sha1[:5])
    assert sims.shape == (5,) and np.isfinite(sims).all()
    bank._load.cache_clear()


def test_l2sp_is_zero_at_init_and_positive_after_change():
    top = TinyTop()
    tower = FinetuneFaceTower(top, torch.zeros(16), torch.ones(16), HeadConfig(emb_dim=8))
    assert float(tower.l2sp()) == 0.0
    with torch.no_grad():
        top.fc6.weight.add_(0.1)
    assert float(tower.l2sp()) > 0.0
