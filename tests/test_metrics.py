import numpy as np
import pytest

from flag.config import LIST_KEYS
from flag.metrics import bootstrap_eer_ci, eer, eer_bruteforce, overall


def _scores(n=2000, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.normal(size=n) + shift * y
    return y, s


@pytest.mark.parametrize("shift", [0.0, 0.5, 1.0, 2.0])
def test_eer_matches_bruteforce(shift):
    y, s = _scores(shift=shift)
    assert abs(eer(y, s) - eer_bruteforce(y, s)) < 0.01


def test_eer_extremes_and_direction():
    y = np.array([0, 0, 1, 1])
    assert eer(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(0.0, abs=1e-9)
    assert eer(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(1.0, abs=1e-9)


def test_eer_matches_official_formula_on_negated_scores():
    """Official scorer: roc_curve(gt, -submitted). Submitting -similarity must give eer(similarity)."""
    from scipy.interpolate import interp1d
    from scipy.optimize import brentq
    from sklearn.metrics import roc_curve

    y, s = _scores(shift=0.8, seed=3)
    submitted = -s
    fpr, tpr, _ = roc_curve(y, -submitted)
    official = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    assert eer(y, s) == pytest.approx(official)


def test_eer_input_validation():
    with pytest.raises(ValueError):
        eer([1, 1], [0.1, 0.2])
    with pytest.raises(ValueError):
        eer([0, 1], [0.1, np.nan])
    with pytest.raises(ValueError):
        eer([0, 1, 1], [0.1, 0.2])


def test_overall_requires_all_lists():
    vals = {k: 0.1 * (i + 1) for i, k in enumerate(LIST_KEYS)}
    assert overall(vals) == pytest.approx(0.25)
    vals.pop(LIST_KEYS[0])
    with pytest.raises(KeyError):
        overall(vals)


def test_bootstrap_ci_brackets_point_estimate():
    y, s = _scores(shift=1.0)
    groups = np.arange(len(y)) % 20
    point, lo, hi = bootstrap_eer_ci(y, s, groups, n_boot=200)
    assert lo <= point <= hi
    assert hi - lo < 0.1
