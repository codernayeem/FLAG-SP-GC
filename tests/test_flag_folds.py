"""tailor_v12 step 4: FLAG K-fold holdout (tv1.split.holdout_ids fold option)."""

import pytest

pytest.importorskip("tv1")
from tv1 import split as SP  # noqa: E402

try:
    SP.flag_ids()
except Exception:  # noqa: BLE001  (feature caches absent)
    pytest.skip("feature caches not available", allow_module_level=True)


def test_default_unchanged():
    assert SP.holdout_ids(0) == SP._holdout_ids(0) == SP.holdout_ids(0, None)


def test_folds_partition_flag_ids():
    folds = SP.flag_folds(0)
    ids = set(SP.flag_ids())
    assert len(folds) == SP.N_FLAG_FOLDS
    assert set().union(*folds) == ids
    assert sum(len(f) for f in folds) == len(ids)
    assert folds[0] == ids & SP.holdout_ids(0)


def test_external_part_fixed():
    ids = set(SP.flag_ids())
    base = SP.holdout_ids(0) - ids
    for k in range(SP.N_FLAG_FOLDS):
        h = SP.holdout_ids(0, k)
        assert h - ids == base
        assert h & ids == SP.flag_folds(0)[k]
    assert SP.holdout_ids(0, 0) == SP.holdout_ids(0)
