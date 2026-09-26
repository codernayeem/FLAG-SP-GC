"""P08 fusion: synthetic data only (no features, runs or dev labels needed)."""

import json

import numpy as np
import pandas as pd
import pytest
from test_validation import _rows

from flag.fusion.__main__ import fuse_runs, resolve_norm
from flag.fusion.core import fuse, normalise, rank01, zscore
from flag.fusion.data import CVList, align_oof, subset
from flag.fusion.fit import fit_weights, nested_cv, simplex_grid
from flag.fusion.select import apply_to_dev, fit_fusion
from flag.validation.evaluate import cv_table, evaluate, fold_results, oof_frame
from flag.validation.pairs import make_folds

CONDS = ("Std-En", "Gen-En")


def _lists(n_folds=4, n=200, seed=0, noise=(0.7, None), ids_per_list=10) -> list[CVList]:
    """Systems: label + N(0, sd) for a float sd, pure noise for None."""
    rng = np.random.default_rng(seed)
    out = []
    for f in range(n_folds):
        for c in CONDS:
            y = (rng.random(n) < 0.5).astype(int)
            cols = [
                rng.normal(size=n) if sd is None else y + rng.normal(scale=sd, size=n)
                for sd in noise
            ]
            groups = np.array([f"id{f}_{k % ids_per_list}" for k in range(n)])
            pid = np.array([f"f{f}/{c}#{k:05d}" for k in range(n)])
            out.append(CVList(f, c, pid, y, groups, np.column_stack(cols)))
    return out


def test_zscore_fusion_is_weighted_sum_of_per_list_zscores():
    rng = np.random.default_rng(1)
    S = rng.normal(size=(50, 3)) * [1, 5, 0.1] + [0, 3, -2]
    w = np.array([0.2, 0.5, 0.3])
    expect = sum(w[j] * (S[:, j] - S[:, j].mean()) / S[:, j].std() for j in range(3))
    np.testing.assert_allclose(fuse(S, w, "zscore"), expect)
    np.testing.assert_allclose(zscore(np.ones(4)), 0.0)


def test_rank_fusion_invariant_to_monotone_transform():
    rng = np.random.default_rng(2)
    S = rng.normal(size=(80, 2))
    T = np.column_stack([np.exp(3 * S[:, 0]) + 5, S[:, 1] ** 3])
    np.testing.assert_allclose(fuse(S, [0.6, 0.4], "rank"), fuse(T, [0.6, 0.4], "rank"))
    assert rank01(np.array([3.0, 1.0, 2.0])).tolist() == [1.0, 0.0, 0.5]


def test_simplex_grid():
    g = simplex_grid(3, 0.1)
    assert len(g) == 66
    np.testing.assert_allclose(g.sum(axis=1), 1.0)
    assert (g >= 0).all()
    assert len(simplex_grid(4, 0.1)) == 286


@pytest.mark.parametrize("norm", ["zscore", "zscore_fixed", "rank"])
def test_grid_recovers_better_system_when_other_is_noise(norm):
    lists = _lists(noise=(0.7, None))
    w = fit_weights(lists, "grid", norm).weights
    assert w[0] >= 0.9, w


def test_logistic_recovers_better_system():
    w = fit_weights(_lists(noise=(0.7, None)), "logistic", "zscore").weights
    assert w[0] > 0.8 and w.sum() == pytest.approx(1.0) and (w >= 0).all()


@pytest.mark.parametrize("norm", ["zscore", "rank", "zscore_fixed"])
def test_fusing_one_list_does_not_depend_on_another(norm):
    rng = np.random.default_rng(3)
    dev = pd.DataFrame(
        {
            "track": ["no_gender"] * 60 + ["gender"] * 60,
            "lang": "English",
            "pair_id": [f"p{i}" for i in range(120)],
            "A": rng.normal(size=120),
            "B": rng.normal(size=120),
        }
    )
    grp = {
        "systems": ["A", "B"],
        "weights": {"A": 0.7, "B": 0.3},
        "method": "grid",
        "norm": norm,
        "norm_stats": {"A": {"mean": 0.1, "std": 2.0}, "B": {"mean": -1.0, "std": 0.5}},
    }
    if norm != "zscore_fixed":
        grp["norm_stats"] = None
    first = apply_to_dev(dev, {"all": grp})
    changed = dev.copy()
    other = changed.track == "gender"
    changed.loc[other, ["A", "B"]] = rng.normal(size=(other.sum(), 2)) * 10 + 4
    second = apply_to_dev(changed, {"all": grp})
    keep = first.track == "no_gender"
    np.testing.assert_allclose(first[keep].similarity, second[keep].similarity)
    assert first.pair_id.tolist() == dev.pair_id.tolist()


@pytest.mark.parametrize("method", ["logistic", "grid"])
def test_nested_fusion_ignores_labels_of_evaluated_fold(method):
    lists = _lists(noise=(0.8, 1.2))
    base = nested_cv(lists, method, "zscore")
    rng = np.random.default_rng(9)
    tampered = [
        (
            CVList(
                tl.fold, tl.condition, tl.pair_id, rng.permutation(tl.labels), tl.groups, tl.scores
            )
            if tl.fold == 0
            else tl
        )
        for tl in lists
    ]
    again = nested_cv(tampered, method, "zscore")
    for tl, a, b in zip(lists, base.fused, again.fused, strict=True):
        if tl.fold == 0:
            np.testing.assert_array_equal(a, b)
    assert base.fold_weights[0] == again.fold_weights[0]


def test_fit_fusion_prunes_near_duplicate_and_reports_acceptance():
    lists = _lists(noise=(0.7, None))
    dup = [
        CVList(
            tl.fold,
            tl.condition,
            tl.pair_id,
            tl.labels,
            tl.groups,
            np.column_stack([tl.scores, 2 * tl.scores[:, 0] + 1e-3 * np.arange(len(tl.labels))]),
        )
        for tl in lists
    ]
    groups = fit_fusion(dup, ["good", "noise", "copy"], "zscore", n_boot=50)
    g = groups["all"]
    pruned = [p["system"] for p in g["pruning"] if not p["kept"]]
    assert len(pruned) == 1 and pruned[0] in ("good", "copy")
    assert pruned[0] not in g["systems"] and len({"good", "copy"} & set(g["systems"])) == 1
    acc = g["acceptance"]
    assert acc["best_single"] in ("good", "copy")
    assert isinstance(acc["accepted"], bool) and acc["recommendation"]


def test_per_condition_falls_back_to_heard_lists():
    lists = _lists(noise=(0.7, 1.0))
    groups = fit_fusion(lists, ["a", "b"], "zscore", per_condition=True, n_boot=20)
    assert set(groups) == {"heard", "unheard"}
    assert "heard lists" in groups["unheard"]["source"]
    assert groups["unheard"]["weights"] == groups["heard"]["weights"]


def test_align_oof_rejects_different_lists():
    lists = _lists(n_folds=2, noise=(0.7, None))
    oof = pd.DataFrame(
        {
            "fold": np.repeat([tl.fold for tl in lists], [len(tl.labels) for tl in lists]),
            "condition": np.repeat(
                [tl.condition for tl in lists], [len(tl.labels) for tl in lists]
            ),
            "pair_id": np.concatenate([tl.pair_id for tl in lists]),
            "label": np.concatenate([tl.labels for tl in lists]),
            "group": np.concatenate([tl.groups for tl in lists]),
            "similarity": np.concatenate([tl.scores[:, 0] for tl in lists]),
        }
    )
    aligned = align_oof({"a": oof, "b": oof.assign(similarity=oof.similarity * 2)})
    assert len(aligned) == len(lists) and aligned[0].scores.shape[1] == 2
    assert subset(aligned, [1])[0].scores.shape[1] == 1
    bad = oof.assign(label=1 - oof.label)
    with pytest.raises(ValueError, match="same local-CV lists"):
        align_oof({"a": oof, "b": bad})


def test_fold_results_match_evaluate_and_oof_frame():
    rows = _rows()
    folds = make_folds(rows, n_folds=4)

    class Noisy:
        def fit(self, train):
            ident = rows.set_index("row_id").identity

            def score(pairs):
                same = ident[pairs.voice_row].to_numpy() == ident[pairs.face_row].to_numpy()
                rng = np.random.default_rng(len(pairs))
                return same + rng.normal(scale=0.8, size=len(pairs))

            return score

    res = fold_results(Noisy(), rows, folds)
    pd.testing.assert_frame_equal(
        cv_table(res, n_boot=30), evaluate(Noisy(), rows, folds, n_boot=30)
    )
    oof = oof_frame(res)
    assert list(oof.columns) == ["fold", "condition", "pair_id", "label", "group", "similarity"]
    assert len(oof) == sum(len(tl.labels) for r in res for tl, _ in r.values())
    assert not oof.duplicated(["fold", "condition", "pair_id"]).any()


def _write_run(d, lists, j, dev):
    d.mkdir(parents=True)
    n = [len(tl.labels) for tl in lists]
    pd.DataFrame(
        {
            "fold": np.repeat([tl.fold for tl in lists], n),
            "condition": np.repeat([tl.condition for tl in lists], n),
            "pair_id": np.concatenate([tl.pair_id for tl in lists]),
            "label": np.concatenate([tl.labels for tl in lists]),
            "group": np.concatenate([tl.groups for tl in lists]),
            "similarity": np.concatenate([tl.scores[:, j] for tl in lists]),
        }
    ).to_parquet(d / "oof.parquet", index=False)
    dev.assign(similarity=dev[f"s{j}"])[["track", "lang", "pair_id", "similarity"]].to_parquet(
        d / "dev_scores.parquet", index=False
    )


def test_cli_end_to_end(tmp_path):
    lists = _lists(noise=(0.7, 0.9))
    rng = np.random.default_rng(5)
    keys = [("no_gender", "English"), ("no_gender", "Bangla"), ("gender", "English")]
    dev = pd.DataFrame(
        [(t, lang, f"{t}{lang}{i}") for t, lang in keys for i in range(30)],
        columns=["track", "lang", "pair_id"],
    ).assign(s0=rng.normal(size=90), s1=rng.normal(size=90))
    runs = [tmp_path / "runA", tmp_path / "runB"]
    for j, d in enumerate(runs):
        _write_run(d, lists, j, dev)
    out = tmp_path / "fused"
    rep = fuse_runs(runs, out, norm="auto", n_boot=20, per_condition=True, tier_a=False)
    assert rep["norm"] == "zscore_fixed"
    fused = pd.read_parquet(out / "dev_scores.parquet")
    assert list(fused.columns) == ["track", "lang", "pair_id", "similarity"]
    assert fused.pair_id.tolist() == dev.pair_id.tolist()
    assert np.isfinite(fused.similarity).all()
    saved = json.loads((out / "fusion.json").read_text())
    assert set(saved["groups"]) == {"heard", "unheard"}
    for g in saved["groups"].values():
        assert {"weights", "method", "cv", "diversity", "acceptance"} <= set(g)


def test_per_list_norm_on_dev_needs_tier_a():
    with pytest.raises(SystemExit):
        resolve_norm("zscore", tier_a=False)
    assert resolve_norm("zscore", tier_a=True) == "zscore"
    assert resolve_norm("auto", tier_a=True) == "zscore"


def test_normalise_rejects_bad_input():
    with pytest.raises(ValueError):
        normalise(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        normalise(np.ones((3, 2)), "zscore_fixed")
