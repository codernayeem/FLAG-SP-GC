"""P09 remainder: report deltas, correlation, verdicts, policy warnings, plan-day."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from flag import ledger
from flag.config import LIST_KEYS
from flag.submit import write_zip

ORDER = {k: [f"p{i}" for i in range(20)] for k in LIST_KEYS}


def _zip(tmp_path, name, seed):
    rng = np.random.default_rng(seed)
    scores = {k: pd.Series(rng.normal(size=20), index=ids) for k, ids in ORDER.items()}
    return write_zip(scores, tmp_path / name, ORDER, sign=1)


def test_report_deltas_and_correlation(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    monkeypatch.setattr("flag.validation.calibration.MIN_RESULTS", 3)
    locals_ = [[30.0, 40.0, 35.0, 45.0], [29.0, 39.0, 34.0, 44.0], [28.0, 38.0, 33.0, 43.0]]
    for i, loc in enumerate(locals_):
        sid = ledger.add(str(_zip(tmp_path, f"{i}.zip", i)), f"h{i}", local=loc, path=path)
        ledger.result(sid, [v + 2.0 * (i + 1) for v in loc], path=path)
    view = ledger.report(path)
    assert view.loc[0, "delta_no_gender_English"] == pytest.approx(2.0)
    assert view.loc[2, "delta_gender_Bangla"] == pytest.approx(6.0)
    assert view.loc[1, "delta_overall"] == pytest.approx(4.0)
    assert "over 3 submissions: -1.000" in ledger.correlation(path)


def test_correlation_needs_enough_results(tmp_path):
    assert "need" in ledger.correlation(tmp_path / "ledger.csv")


def test_result_prints_verdict(tmp_path, capsys):
    path = tmp_path / "ledger.csv"
    a = ledger.add(str(_zip(tmp_path, "a.zip", 0)), "base", local=[30.0] * 4, path=path)
    ledger.result(a, [36.0] * 4, path=path)
    b = ledger.add(str(_zip(tmp_path, "b.zip", 1)), "one change", local=[29.0] * 4, path=path)
    ledger.result(b, [37.0] * 4, path=path)
    c = ledger.add(str(_zip(tmp_path, "c.zip", 2)), "another", local=[28.0] * 4, path=path)
    ledger.result(c, [35.0] * 4, path=path)
    out = capsys.readouterr().out
    assert "reference point" in out
    assert f"{b}: NOT CONFIRMED" in out and f"{c}: CONFIRMED" in out


def test_add_warns_on_policy(tmp_path, capsys):
    path = tmp_path / "ledger.csv"
    ledger.add(str(_zip(tmp_path, "a.zip", 0)), "new encoder; new loss", path=path)
    out = capsys.readouterr().out
    assert "un-evaluated" in out and "several changes" in out


def _pending(tmp_path, entries):
    p = tmp_path / "pending.yaml"
    p.write_text(yaml.safe_dump(entries))
    return p


def _entry(name, gain, unc, local=33.0, zip_="subs/none.zip"):
    return {
        "name": name,
        "zip": zip_,
        "hypothesis": name,
        "expected_gain": gain,
        "uncertainty": unc,
        "local_overall": local,
    }


def test_plan_day_orders_and_skips(tmp_path):
    path = tmp_path / "ledger.csv"
    done = _zip(tmp_path, "done.zip", 0)
    ledger.add(str(done), "h", local=[30.0] * 4, path=path)
    pending = _pending(
        tmp_path,
        [
            _entry("low", 1.0, 2.0),
            _entry("high", 2.0, 0.5),
            _entry("mid", 3.0, 2.0),
            _entry("unevaluated", 9.0, 1.0, local=None),
            _entry("submitted", 9.0, 1.0, zip_=str(done)),
        ],
    )
    now = datetime(2026, 11, 20, tzinfo=timezone.utc)
    queue, notes = ledger.plan_day(pending, path, now)
    assert queue.name.tolist() == ["high", "mid", "low"]
    assert any("unevaluated" in n for n in notes) and any("submitted" in n for n in notes)


def test_plan_day_caps_by_daily_budget_and_reserve(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    pending = _pending(tmp_path, [_entry(f"e{i}", float(i), 1.0) for i in range(6)])
    after = datetime(2026, 11, 20, tzinfo=timezone.utc)
    before = datetime(2026, 10, 1, tzinfo=timezone.utc)
    monkeypatch.setitem(ledger.LIMITS, "progress", {"day": 4, "total": 150})
    queue, _ = ledger.plan_day(pending, path, after)
    assert queue.name.tolist() == ["e5", "e4", "e3", "e2"]
    monkeypatch.setitem(ledger.LIMITS, "progress", {"day": 15, "total": 22})
    queue, notes = ledger.plan_day(pending, path, before)
    assert queue.name.tolist() == ["e5", "e4"]
    assert any("20 reserved" in n for n in notes) and any("deferred" in n for n in notes)
    queue, _ = ledger.plan_day(pending, path, after)
    assert len(queue) == 6


def test_plan_day_rejects_bad_schema(tmp_path):
    bad = _pending(tmp_path, [{"name": "x", "zip": "z"}])
    with pytest.raises(ValueError, match="missing"):
        ledger.plan_day(bad, tmp_path / "ledger.csv")


def test_repo_pending_file_parses():
    assert ledger.load_pending().empty
