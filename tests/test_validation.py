import numpy as np
import pandas as pd
import pytest

from flag.validation.evaluate import CONDITIONS, evaluate
from flag.validation.pairs import (
    LIST_COLUMNS,
    UNIQUE_VOICE_RATIO,
    build_list,
    list_structure,
    make_folds,
)


def _rows(n_ids=20, per_id=40, seed=0):
    """Synthetic train rows: each voice file is shared by 2 consecutive face frames."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n_ids):
        ident, gender = f"id{i:03d}", "m" if i % 2 else "f"
        for j in range(per_id):
            recs.append(
                {
                    "split": "train",
                    "identity": ident,
                    "gender": gender,
                    "voice_sha1": f"v{i}_{j // 2}",
                    "face_sha1": f"f{i}_{j}",
                    "voice_path": f"v{i}_{j // 2}.wav",
                    "face_path": f"f{i}_{j}.jpg",
                }
            )
    df = pd.DataFrame(recs)
    df["row_id"] = rng.permutation(len(df))
    return df


def test_folds_partition_identities_and_balance_gender():
    rows = _rows()
    folds = make_folds(rows, n_folds=5)
    flat = [i for f in folds for i in f]
    assert sorted(flat) == sorted(rows.identity.unique())
    g = rows.drop_duplicates("identity").set_index("identity").gender
    for f in folds:
        assert set(g[f]) == {"m", "f"}


@pytest.mark.parametrize("same_gender", [False, True])
def test_build_list_labels_and_structure(same_gender):
    rows = _rows()
    tl = build_list(rows, same_gender, seed=1, name="t", n_pairs=300)
    assert list(tl.pairs.columns) == LIST_COLUMNS
    assert "identity" not in tl.pairs.columns
    s = list_structure(tl.pairs)
    assert s["unique_voice_ratio"] == pytest.approx(UNIQUE_VOICE_RATIO, abs=0.01)
    assert 0.4 < tl.labels.mean() < 0.6
    ident = rows.set_index("row_id").identity
    gender = rows.set_index("row_id").gender
    vi = ident[tl.pairs.voice_row].to_numpy()
    fi = ident[tl.pairs.face_row].to_numpy()
    assert ((vi == fi) == tl.labels.astype(bool)).all()
    if same_gender:
        neg = tl.labels == 0
        vg = gender[tl.pairs.voice_row].to_numpy()
        fg = gender[tl.pairs.face_row].to_numpy()
        assert (vg[neg] == fg[neg]).all()


class _OracleSystem:
    """Cheats through a closure over identities: must give EER 0 and must never see held-out ids."""

    def fit(self, train):
        self.seen = set(train.identity)
        ident = self.ident

        def score(pairs):
            assert "identity" not in pairs.columns
            return (ident[pairs.voice_row].to_numpy() == ident[pairs.face_row].to_numpy()).astype(
                float
            )

        return score


def test_evaluate_oracle_and_no_leak():
    rows = _rows()
    folds = make_folds(rows, n_folds=4)
    sys = _OracleSystem()
    sys.ident = rows.set_index("row_id").identity
    df = evaluate(sys, rows, folds, n_boot=50)
    pooled = df.set_index("fold").loc["pooled"]
    assert pooled["Std-En"] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(pooled["Std-Un"])
    assert set(CONDITIONS) <= set(df.columns)


def test_evaluate_rejects_bad_scorer():
    rows = _rows()

    class Bad:
        def fit(self, train):
            return lambda pairs: np.full(len(pairs) - 1, 0.5)

    with pytest.raises(ValueError):
        evaluate(Bad(), rows, make_folds(rows, n_folds=4), n_boot=10)
