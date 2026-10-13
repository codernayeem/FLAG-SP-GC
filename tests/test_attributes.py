"""Attribute helpers and column specs (no GPU, no weights)."""

import numpy as np
import pytest

pytest.importorskip("tailor")
from tailor import attributes as A  # noqa: E402


def test_column_specs():
    assert A.FACE_COLUMNS["mivolo_v2"] == ["age_years", "p_male"]
    assert A.FACE_COLUMNS["insightface_genderage"] == ["p_male", "age_years"]
    assert A.VOICE_COLUMNS["audeering_age_gender"] == ["age_years", "p_female", "p_male", "p_child"]
    assert A.VOICE_COLUMNS["moorlee_gender"] == ["p_male"]


def test_pinned_revisions_are_full_shas():
    for _, rev in (A.MIVOLO, A.AUDEERING, A.MOORLEE, A.ECAPA_SB, A.COMMONLANG):
        assert len(rev) == 40 and set(rev) <= set("0123456789abcdef")


def test_centre_crop():
    w = np.arange(100, dtype=np.float32)
    assert np.array_equal(A.centre_crop(w, 200), w)
    c = A.centre_crop(w, 40)
    assert len(c) == 40 and c[0] == 30 and c[-1] == 69


def test_moorlee_crop_rule():
    short = np.zeros(A.SR * 59, np.float32)
    assert len(A.moorlee_crop(short)) == len(short)
    assert len(A.moorlee_crop(np.zeros(A.SR * 61, np.float32))) == A.SR * 30


def test_probs_sum_to_one_for_logits_and_logprobs():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 45)) * 5
    p = A.probs_from_scores(logits)
    assert p.shape == (5, 45) and np.allclose(p.sum(1), 1, atol=1e-5) and (p >= 0).all()
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    assert np.allclose(A.probs_from_scores(logp), p, atol=1e-5)


def test_p_male_complement():
    assert np.allclose(A.p_male_from_p_female(np.array([0.2, 1.0])), [[0.8], [0.0]])


def test_group_by_length_no_padding():
    g = A.group_by_length([5, 7, 5, 5, 7], max_batch=2)
    assert sorted(i for b in g for i in b) == [0, 1, 2, 3, 4]
    lens = [5, 7, 5, 5, 7]
    assert all(len({lens[i] for i in b}) == 1 and len(b) <= 2 for b in g)
