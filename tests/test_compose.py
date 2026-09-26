import json

import numpy as np
import pandas as pd
import pytest
from flag import compose
from flag.validation.evaluate import ALL_CONDITIONS


def _run(tmp_path, name, value, tracks=("no_gender", "gender"), seeds=(0, 1, 2)):
    d = tmp_path / name
    d.mkdir()
    rows = [{"fold": f, **{c: value for c in ALL_CONDITIONS}} for f in ("0", "pooled")]
    pd.DataFrame(rows).to_csv(d / "cv.csv", index=False)
    (d / "summary.json").write_text(
        json.dumps({"config": name, "fold_seeds": list(seeds), "protocol": "v2"})
    )
    dev = pd.DataFrame(
        [
            {"track": t, "lang": "English", "pair_id": f"{t}{i}", "similarity": value}
            for t in tracks
            for i in range(3)
        ]
    )
    dev.to_parquet(d / "dev_scores.parquet", index=False)
    return d


def test_compose_takes_std_columns_and_gender_columns_from_the_right_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAG_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("FLAG_DOCS", str(tmp_path / "docs"))
    a, b = _run(tmp_path, "a", 10.0), _run(tmp_path, "b", 20.0)
    d = compose.compose(a, b)
    cv = pd.read_csv(d / "cv.csv").set_index("fold")
    assert cv.loc["pooled", "Std-En"] == 10.0 and cv.loc["pooled", "Std-Seen"] == 10.0
    assert cv.loc["pooled", "Gen-En"] == 20.0 and cv.loc["pooled", "Gen-Shift"] == 20.0
    assert cv.loc["pooled", "overall"] == pytest.approx(15.0)
    dev = pd.read_parquet(d / "dev_scores.parquet")
    assert set(dev[dev.track == "no_gender"].similarity) == {10.0}
    assert set(dev[dev.track == "gender"].similarity) == {20.0}
    assert len(dev) == 6
    assert "per-track composition" in (tmp_path / "docs" / "RESULTS.md").read_text(encoding="utf-8")


def test_compose_refuses_different_fold_seeds(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAG_RUNS", str(tmp_path / "runs"))
    a = _run(tmp_path, "a", 10.0)
    b = _run(tmp_path, "b", 20.0, seeds=(0,))
    with pytest.raises(ValueError):
        compose.compose(a, b)


def test_compose_dev_requires_both_tracks():
    only_std = pd.DataFrame(
        {"track": ["no_gender"], "lang": ["English"], "pair_id": ["x"], "similarity": [np.nan]}
    )
    with pytest.raises(ValueError):
        compose.compose_dev(only_std, only_std)


def test_make_system_uses_pipeline_when_configured():
    from flag.models.head import HeadConfig
    from flag.models.train import HeadSystem
    from flag.run import make_system
    from flag.scoring.pipeline import PipelineSystem

    sys_plain, pipe = make_system(HeadConfig(), {})
    assert isinstance(sys_plain, HeadSystem) and pipe is None
    sys_pipe, pipe = make_system(HeadConfig(), {"scoring": ["cosine", "as_norm_train_cohort"]})
    assert isinstance(sys_pipe, PipelineSystem) and "as_norm_train_cohort" in pipe.label()


def test_team_fusion_rank_average_is_monotone_invariant_and_per_list(monkeypatch):
    from flag import config
    from flag.config import LIST_KEYS
    from flag.team_fusion import fuse

    monkeypatch.setattr(config, "TRANSDUCTIVE_TIER_A", True)
    rng = np.random.default_rng(0)
    ids = [f"p{i}" for i in range(50)]
    a = {k: pd.Series(rng.normal(size=50), index=ids) for k in LIST_KEYS}
    b = {k: np.exp(s) * 3 for k, s in a.items()}  # monotone transform of a
    fused = fuse([a, b], [1, 1], "rank")
    for k in LIST_KEYS:
        assert (np.argsort(fused[k].to_numpy()) == np.argsort(a[k].to_numpy())).all()
    monkeypatch.setattr(config, "TRANSDUCTIVE_TIER_A", False)
    with pytest.raises(PermissionError):
        fuse([a, b], [1, 1], "rank")


def test_read_similarities_inverts_the_submission_sign(tmp_path):
    from flag.config import LIST_KEYS
    from flag.submit import read_similarities, write_zip

    ids = ["x", "y", "z"]
    sims = {k: pd.Series([0.9, 0.1, 0.5], index=ids) for k in LIST_KEYS}
    order = {k: ids for k in LIST_KEYS}
    z = write_zip(sims, tmp_path / "s.zip", order, sign=-1)
    back = read_similarities(z, sign=-1)
    for k in LIST_KEYS:
        np.testing.assert_allclose(back[k].to_numpy(), [0.9, 0.1, 0.5], atol=1e-6)
