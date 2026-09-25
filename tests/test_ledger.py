from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from flag import ledger
from flag.config import LIST_KEYS
from flag.submit import write_zip

ORDER = {k: [f"p{i}" for i in range(20)] for k in LIST_KEYS}


def _zip(tmp_path, name, seed, scale=1.0, offset=0.0):
    rng = np.random.default_rng(seed)
    scores = {
        k: pd.Series(rng.normal(size=20) * scale + offset, index=ids) for k, ids in ORDER.items()
    }
    return write_zip(scores, tmp_path / name, ORDER, sign=1)


def test_add_result_and_daily_budget(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    monkeypatch.setitem(ledger.LIMITS, "progress", {"day": 2, "total": 150})
    now = datetime(2026, 9, 27, 10, tzinfo=timezone.utc)
    sid = ledger.add(str(_zip(tmp_path, "a.zip", 0)), "h1", now=now, path=path)
    ledger.add(str(_zip(tmp_path, "b.zip", 1)), "h2", now=now, path=path)
    with pytest.raises(RuntimeError, match="budget"):
        ledger.add(str(_zip(tmp_path, "c.zip", 2)), "h3", now=now, path=path)
    next_day = datetime(2026, 9, 28, tzinfo=timezone.utc)
    ledger.add(str(_zip(tmp_path, "c.zip", 2)), "h3", now=next_day, path=path)
    ledger.result(sid, [30.0, 34.0, 32.0, 40.0], path=path)
    df = ledger.load(path)
    assert len(df) == 3
    assert df.loc[df.sub_id == sid, "dev_overall"].item() == pytest.approx(34.0)


def test_same_zip_twice_refused(tmp_path):
    path = tmp_path / "ledger.csv"
    z = _zip(tmp_path, "a.zip", 0)
    ledger.add(str(z), "h", path=path)
    with pytest.raises(RuntimeError, match="already"):
        ledger.add(str(z), "h", path=path)


def test_near_duplicate_warning(tmp_path, capsys):
    path = tmp_path / "ledger.csv"
    ledger.add(str(_zip(tmp_path, "a.zip", 0)), "h", path=path)
    ledger.add(str(_zip(tmp_path, "b.zip", 0, scale=2.0, offset=1.0)), "rescaled copy", path=path)
    assert "near-duplicate" in capsys.readouterr().out
