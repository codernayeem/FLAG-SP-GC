import pytest

from flag.config import LIST_KEYS
from flag.estimator import CELLS, KNOWN, LABELLER, estimate, pseudo_labels

pytestmark = pytest.mark.skipif(not LABELLER.exists(), reason="labeller zip not present")


def test_pseudo_labels_are_half_positive_per_list():
    labels = pseudo_labels(LABELLER)
    for k in LIST_KEYS:
        assert labels[k].sum() == len(labels[k]) // 2


def test_labeller_estimates_its_own_real_eer():
    real = KNOWN["skt_p006"][1]
    est = estimate(LABELLER, LABELLER)
    for c, r in zip(CELLS, real, strict=True):
        assert est["proxy"][c] < 0.5
        assert est["estimated_dev"][c] == pytest.approx(r, abs=1.0)
