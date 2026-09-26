import numpy as np
import pandas as pd
import pytest

from flag.features import cache
from flag.features.voice import HOP_S, SR, WHOLE_MAX_S, WIN_S, l2n, windows


def test_write_read_lookup_roundtrip(tmp_path):
    idx = pd.DataFrame({"sha1": ["a", "b", "c"], "path": ["x/a", "x/b", "x/c"]})
    emb = np.arange(12, dtype=np.float32).reshape(3, 4)
    cache.write("enc", idx, emb, {"checkpoint": "t"}, tmp_path)
    got = cache.lookup("enc", ["c", "a", "c"], tmp_path)
    np.testing.assert_allclose(got, emb[[2, 0, 2]])
    _, _, meta = cache.read("enc", tmp_path)
    assert meta["dim"] == 4 and meta["rows"] == 3 and meta["checkpoint"] == "t"
    with pytest.raises(KeyError):
        cache.lookup("enc", ["zzz"], tmp_path)


def test_write_rejects_duplicates_and_nan(tmp_path):
    idx = pd.DataFrame({"sha1": ["a", "a"], "path": ["p", "q"]})
    with pytest.raises(ValueError):
        cache.write("enc", idx, np.zeros((2, 2), np.float32), {}, tmp_path)
    idx = pd.DataFrame({"sha1": ["a", "b"], "path": ["p", "q"]})
    with pytest.raises(ValueError):
        cache.write("enc", idx, np.array([[np.nan, 0], [0, 0]], np.float32), {}, tmp_path)


def test_part_writer_resume_and_finalize(tmp_path):
    pw = cache.PartWriter("enc", tmp_path)
    pw.add(["a", "b"], np.ones((2, 3)), pd.DataFrame({"n_win": [1, 2]}))
    pw.add(["c"], np.zeros((1, 3)), pd.DataFrame({"n_win": [4]}))
    assert pw.done() == {"a", "b", "c"}
    d = cache.finalize("enc", tmp_path, {"a": "pa", "b": "pb", "c": "pc"}, {"checkpoint": "t"})
    idx, emb, _ = cache.read("enc", tmp_path)
    assert idx.sha1.tolist() == ["a", "b", "c"]
    assert idx.path.tolist() == ["pa", "pb", "pc"]
    assert idx.n_win.tolist() == [1, 2, 4]
    np.testing.assert_allclose(emb[2], 0)
    assert not (d / "parts").exists()


def test_windowing():
    short = np.zeros(int(WHOLE_MAX_S * SR))
    assert len(windows(short)) == 1
    long = np.zeros(int(10 * SR))
    ws = windows(long)
    assert all(len(w) == int(WIN_S * SR) for w in ws)
    # windows cover the clip end to end with the configured hop
    assert len(ws) == int((10 - WIN_S) / HOP_S) + 1 or len(ws) == int((10 - WIN_S) / HOP_S) + 2


def test_l2n_unit_norm():
    x = np.random.default_rng(0).normal(size=(5, 7))
    np.testing.assert_allclose(np.linalg.norm(l2n(x), axis=1), 1.0, rtol=1e-6)
