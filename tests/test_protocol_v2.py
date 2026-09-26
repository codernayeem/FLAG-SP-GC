import numpy as np
import pandas as pd
import pytest
from test_validation import _OracleSystem, _rows

from flag.features import cache
from flag.models import bank
from flag.validation.evaluate import (
    ALL_CONDITIONS,
    _run_fold,
    evaluate,
    overall_score,
    seen_holdout,
)
from flag.validation.pairs import make_folds


class _Recorder(_OracleSystem):
    """Oracle that records training rows and refuses '@shift' voices (no shifted features)."""

    def fit(self, train):
        self.train = train
        score = super().fit(train)

        def guarded(pairs):
            if pairs.voice_sha1.str.endswith("@shift").any():
                raise KeyError("no shift cache")
            return score(pairs)

        return guarded


def test_seen_holdout_groups_by_voice_and_never_trains_on_it():
    rows = _rows(n_ids=20, per_id=40)
    folds = make_folds(rows, n_folds=4)
    sys_ = _Recorder()
    sys_.ident = rows.set_index("row_id").identity
    res = _run_fold(sys_, rows, 0, folds[0], seed=0, unheard_rows=None)
    seen_pairs = res["Std-Seen"][0].pairs
    train = sys_.train
    assert not set(train.voice_sha1) & set(seen_pairs.voice_sha1)
    assert not set(train.face_sha1) & set(seen_pairs.face_sha1)
    assert not set(train.identity) & set(folds[0])  # held-out identities stay unseen
    seen_ids = set(sys_.ident[seen_pairs.voice_row])
    assert seen_ids <= set(train.identity)  # Std-Seen uses identities that were trained on


def test_seen_holdout_fraction():
    rows = _rows(n_ids=6, per_id=40)  # 20 voice segments per identity
    hold = seen_holdout(rows, 0.1, seed=0)
    per_id = hold.groupby("identity").voice_sha1.nunique()
    assert (per_id == 2).all()


def test_missing_shift_features_give_nan_not_error():
    rows = _rows()
    sys_ = _Recorder()
    sys_.ident = rows.set_index("row_id").identity
    df = evaluate(sys_, rows, make_folds(rows, n_folds=4), n_boot=20).set_index("fold")
    assert np.isnan(df.loc["pooled", "Std-Shift"])
    assert df.loc["pooled", "Std-En"] == pytest.approx(0.0, abs=1e-6)
    assert df.loc["pooled", "Std-Seen"] == pytest.approx(0.0, abs=1e-6)
    assert set(ALL_CONDITIONS) <= set(df.columns)


def test_overall_uses_shift_as_unheard_stand_in():
    row = pd.Series({"Std-En": 20.0, "Gen-En": 30.0, "Std-Shift": 40.0, "Gen-Shift": 50.0})
    assert overall_score(row) == pytest.approx(35.0)
    row_heard_only = pd.Series({"Std-En": 20.0, "Gen-En": 30.0, "Std-Shift": np.nan})
    assert overall_score(row_heard_only) == pytest.approx(25.0)
    with_real = pd.Series({**row.to_dict(), "Std-Un": 60.0, "Gen-Un": 70.0})
    assert overall_score(with_real) == pytest.approx(45.0)  # real unheard wins over the proxy


def test_bank_resolves_shift_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAG_FEATURES", str(tmp_path))
    bank._load.cache_clear()
    idx = pd.DataFrame({"sha1": ["a", "b"], "path": ["pa", "pb"]})
    cache.write("enc", idx, np.array([[1, 0], [0, 1]], np.float32), {})
    cache.write("enc__shift", idx, np.array([[5, 5], [7, 7]], np.float32), {})
    got = bank.block("enc", ["a", "b@shift", "b"])
    np.testing.assert_allclose(got, [[1, 0], [7, 7], [0, 1]])
    with pytest.raises(KeyError):
        bank.block("other", ["a@shift"])
    bank._load.cache_clear()


def test_results_append_dedups(tmp_path, monkeypatch):
    from flag import results

    monkeypatch.setenv("FLAG_DOCS", str(tmp_path))
    assert results.append("run1", "head x", "local CV: Std-En 30.00", "c", key="k1")
    assert not results.append("run1 again", "head x", "r", "c", key="k1")
    text = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert text.count("<!--key:k1-->") == 1 and "| time (UTC) |" in text


def test_degrade_is_deterministic_and_keeps_length():
    pytest.importorskip("scipy")
    from flag.features.voice import SR, degrade

    rng = np.random.default_rng(0)
    y = (rng.normal(size=SR * 2) * 0.1).astype(np.float32)
    sha = "ab" * 20
    a, kinds_a = degrade(y, sha)
    b, kinds_b = degrade(y, sha)
    if "codec" in kinds_a:
        pytest.skip("codec needs ffmpeg; covered on Kaggle")
    np.testing.assert_allclose(a, b)
    assert kinds_a == kinds_b and len(a) == len(y) and np.isfinite(a).all()


def test_results_merge_file_adds_only_new_keys(tmp_path, monkeypatch):
    from flag import results

    other = tmp_path / "kaggle"
    monkeypatch.setenv("FLAG_DOCS", str(other))
    results.append("a", "m", "r", key="k1")
    results.append("b", "m", "r", key="k2")
    monkeypatch.setenv("FLAG_DOCS", str(tmp_path / "local"))
    results.append("a", "m", "r", key="k1")
    assert results.merge_file(other / "RESULTS.md") == 1
    text = (tmp_path / "local" / "RESULTS.md").read_text(encoding="utf-8")
    assert text.count("<!--key:k1-->") == 1 and "<!--key:k2-->" in text
