import zipfile

import numpy as np
import pandas as pd
import pytest

from flag import config
from flag.config import LIST_KEYS
from flag.submit import read_zip, validate_zip, write_zip

ORDER = {k: [f"{k[0][:1]}{k[1][:1]}{i}" for i in range(5)] for k in LIST_KEYS}


def _scores(order=ORDER, shuffle=True):
    rng = np.random.default_rng(0)
    out = {}
    for k, ids in order.items():
        s = pd.Series(rng.normal(size=len(ids)), index=ids)
        out[k] = s.sample(frac=1, random_state=1) if shuffle else s
    return out


@pytest.mark.parametrize("sign", [1, -1])
def test_sign_applied_once_and_order_follows_list(tmp_path, sign):
    sims = _scores()
    z = write_zip(sims, tmp_path / "s.zip", ORDER, sign=sign)
    assert validate_zip(z, ORDER) == []
    back = read_zip(z)
    for k in LIST_KEYS:
        assert back[k].index.tolist() == ORDER[k]
        np.testing.assert_allclose(
            back[k].to_numpy(), sign * sims[k].reindex(ORDER[k]).to_numpy(), atol=1e-6
        )


def test_archive_layout(tmp_path):
    z = write_zip(_scores(), tmp_path / "s.zip", ORDER, sign=1)
    names = sorted(zipfile.ZipFile(z).namelist())
    assert names == [
        "gender/sub_score_v4_Bangla_unheard.txt",
        "gender/sub_score_v4_English_heard.txt",
        "no_gender/sub_score_v4_Bangla_unheard.txt",
        "no_gender/sub_score_v4_English_heard.txt",
    ]


def test_unset_score_sign_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SCORE_SIGN", None)
    with pytest.raises(RuntimeError, match="SCORE_SIGN"):
        write_zip(_scores(), tmp_path / "s.zip", ORDER)


def test_config_sign_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SCORE_SIGN", -1)
    sims = _scores(shuffle=False)
    back = read_zip(write_zip(sims, tmp_path / "s.zip", ORDER))
    k = LIST_KEYS[0]
    np.testing.assert_allclose(back[k].to_numpy(), -sims[k].to_numpy(), atol=1e-6)


def test_raw_writes_verbatim(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SCORE_SIGN", None)
    sims = _scores(shuffle=False)
    back = read_zip(write_zip(sims, tmp_path / "s.zip", ORDER, raw=True))
    k = LIST_KEYS[1]
    np.testing.assert_allclose(back[k].to_numpy(), sims[k].to_numpy(), atol=1e-6)


@pytest.mark.parametrize("problem", ["missing", "extra", "nan", "inf", "dup", "missing_list"])
def test_bad_scores_rejected(tmp_path, problem):
    sims = _scores(shuffle=False)
    k = LIST_KEYS[2]
    s = sims[k].copy()
    if problem == "missing":
        s = s.iloc[1:]
    elif problem == "extra":
        s.loc["zzz"] = 0.0
    elif problem == "nan":
        s.iloc[0] = np.nan
    elif problem == "inf":
        s.iloc[0] = np.inf
    elif problem == "dup":
        s = pd.concat([s, s.iloc[:1]])
    sims[k] = s
    if problem == "missing_list":
        sims.pop(k)
    with pytest.raises(ValueError):
        write_zip(sims, tmp_path / "s.zip", ORDER, sign=1)


def test_validate_catches_wrong_order(tmp_path):
    z = write_zip(_scores(), tmp_path / "s.zip", ORDER, sign=1)
    bad_order = {k: list(reversed(v)) for k, v in ORDER.items()}
    assert validate_zip(z, bad_order)
