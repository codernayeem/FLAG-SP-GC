"""Checks against the real dataset; skipped when the index has not been built."""

import numpy as np
import pytest
from conftest import real_data_available

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not real_data_available(), reason="real data index not built"),
]


def test_list_sizes():
    from flag.data.index import load_index
    from flag.data.report import EXPECTED_PAIRS

    idx = load_index()
    sizes = idx.groupby(["split", "track", "lang"]).size().to_dict()
    assert sizes == EXPECTED_PAIRS


def test_provided_features_align():
    from flag.config import get_paths
    from flag.data.provided import (
        MIN_DUPLICATE_COSINE,
        duplicate_consistency,
        load_all,
        train_labels,
    )

    rows, emb = load_all()
    assert emb["face"].shape == (len(rows), 4096)
    assert emb["voice"].shape == (len(rows), 192)
    paths = get_paths()
    tr = rows[rows.split == "train"]
    assert (train_labels(paths, "faces") == tr.class_idx.to_numpy()).all()
    assert (train_labels(paths, "voices") == tr.class_idx.to_numpy()).all()
    for m in ("face", "voice"):
        assert np.isfinite(emb[m]).all()
        dup = duplicate_consistency(rows, emb[m], f"{m}_sha1")
        assert dup.min_cos.min() >= MIN_DUPLICATE_COSINE
