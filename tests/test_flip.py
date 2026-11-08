"""tv2.flip (tailor_v11 step 0): flip-averaged face features for frozen systems."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from tv1 import data as D  # noqa: E402
from tv2 import flip as FL  # noqa: E402


def _l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def fake(monkeypatch):
    rng = np.random.default_rng(0)
    sha = np.array(["a", "b", "c"])
    orig = {e: _l2(rng.normal(size=(3, 4)).astype(np.float32)) for e in ("clip_vitl14", "arcface_r100")}
    flipped = {"clip_vitl14": _l2(rng.normal(size=(3, 4)).astype(np.float32))}
    attr = rng.normal(size=(3, 2)).astype(np.float32)
    monkeypatch.setattr(D, "gather", lambda s, e, h: orig[e][[list(sha).index(x) for x in h]].copy())
    monkeypatch.setattr(D, "gather_attr", lambda s, e, h: attr[[list(sha).index(x) for x in h]].copy())
    monkeypatch.setattr(FL, "flip_gather", lambda s, e, h: flipped[e][[list(sha).index(x) for x in h]].copy())
    return sha, orig, flipped, attr


def test_tta_averages_flippable_blocks_only(fake):
    sha, orig, flipped, attr = fake
    encs = ["clip_vitl14", "arcface_r100", "mivolo_v2"]
    x = FL.tta_features("challenge", encs, sha[::-1])
    k = np.sqrt(2)
    want_clip = _l2(orig["clip_vitl14"] + flipped["clip_vitl14"])[::-1] / k
    np.testing.assert_allclose(x[:, :4], want_clip, atol=1e-6)
    np.testing.assert_allclose(x[:, 4:8], orig["arcface_r100"][::-1] / k, atol=1e-6)  # cache is flip-averaged already
    np.testing.assert_allclose(x[:, 8:], attr[::-1], atol=1e-6)  # attribute blocks unchanged
    np.testing.assert_allclose(np.linalg.norm(x[:, :8], axis=1), 1.0, atol=1e-6)


def test_tta_equals_plain_features_when_the_flip_is_the_identity(fake, monkeypatch):
    sha, orig, _, _ = fake
    monkeypatch.setattr(FL, "flip_gather", lambda s, e, h: D.gather(s, e, h))
    encs = ["clip_vitl14", "arcface_r100", "mivolo_v2"]
    np.testing.assert_allclose(FL.tta_features("x", encs, sha), D.features("x", encs, sha), atol=1e-6)


def test_store_appends_without_touching_existing_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(FL, "OUT", tmp_path)
    a = np.eye(3, 4, dtype=np.float32)
    FL.write("s", "clip_vitl14", np.array(["a", "b", "c"]), a, 1.0)
    b = np.ones((2, 4), np.float32)
    FL.write("s", "clip_vitl14", np.array(["c", "d"]), b, 0.9999)  # "c" exists: kept, not overwritten
    idx = pd.read_parquet(tmp_path / "s" / "clip_vitl14" / "index.parquet")
    emb = np.load(tmp_path / "s" / "clip_vitl14" / "emb.npy")
    assert list(idx.sha1) == ["a", "b", "c", "d"] and list(idx.emb_row) == [0, 1, 2, 3]
    np.testing.assert_array_equal(emb[:3], a.astype(np.float16))
    np.testing.assert_array_equal(emb[3], b[1].astype(np.float16))
    assert json.loads((tmp_path / "s" / "clip_vitl14" / "meta.json").read_text())["faces"] == 4
    assert FL.missing("s", ["clip_vitl14", "facenet"], np.array(["a", "d", "e"])) == {"clip_vitl14": 1, "facenet": 3}


def test_flip_gather_refuses_missing_faces(tmp_path, monkeypatch):
    monkeypatch.setattr(FL, "OUT", tmp_path)
    FL.write("s", "facenet", np.array(["a"]), np.ones((1, 4), np.float32), 1.0)
    with pytest.raises(AssertionError):
        FL.flip_gather("s", "facenet", np.array(["a", "z"]))


def test_horizontal_flip_mirrors_both_inputs():
    imgs = {"r224": np.arange(2 * 224 * 224 * 3, dtype=np.uint32).reshape(2, 224, 224, 3).astype(np.uint8),
            "fn": np.arange(2 * 160 * 160 * 3, dtype=np.uint32).reshape(2, 160, 160, 3).astype(np.uint8)}
    f = FL.prep(imgs, slice(0, 2), True)
    np.testing.assert_array_equal(f[1]["r224"], imgs["r224"][1][:, ::-1])
    np.testing.assert_array_equal(f[0]["fn"][:, 0], imgs["fn"][0][:, -1])
    assert FL.prep(imgs, slice(0, 1), False)[0]["r224"].tobytes() == imgs["r224"][0].tobytes()
