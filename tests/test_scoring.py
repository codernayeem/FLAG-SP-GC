"""P07 scoring pipeline on synthetic features (no real data needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flag import config
from flag.features import cache
from flag.models import bank
from flag.models.head import HeadConfig
from flag.models.train import fit_head
from flag.scoring import PipelineSystem, ScoringPipeline, TransductiveNotAllowed
from flag.scoring.ablate import ablate, variants, write_report
from flag.scoring.pipeline import gender_from_pair_id
from flag.scoring.registry import REGISTRY, TIER_A

N_ID, PER_ID, N_TRAIN_ID = 12, 6, 8
CFG = HeadConfig(
    face_encoders=("synf",),
    voice_encoders=("synv",),
    hidden=16,
    emb_dim=8,
    p_in=0.1,
    p_hidden=0.0,
    epochs=3,
    P=4,
    K=2,
    avg_last=1,
)


def _synthetic_rows(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    z = rng.normal(size=(N_ID, 6))
    a, b = rng.normal(size=(6, 16)), rng.normal(size=(6, 8))
    rows, faces, voices = [], {}, {}
    for i in range(N_ID):
        g = "m" if i % 2 == 0 else "f"
        shift = 1.5 if g == "m" else -1.5
        for k in range(PER_ID):
            f, v = f"f{i:02d}_{k}", f"v{i:02d}_{k}"
            faces[f] = z[i] @ a + shift + 0.5 * rng.normal(size=16)
            voices[v] = z[i] @ b + shift + 0.5 * rng.normal(size=8)
            rows.append(
                {
                    "split": "train",
                    "identity": f"id{i:02d}",
                    "gender": g,
                    "face_sha1": f,
                    "voice_sha1": v,
                    "face_path": f"faces/{f}.jpg",
                    "voice_path": f"voices/{v}.wav",
                }
            )
    df = pd.DataFrame(rows)
    return df.assign(row_id=np.arange(len(df))), {"synf": faces, "synv": voices}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("features")
    rng = np.random.default_rng(0)
    rows, feats = _synthetic_rows(rng)
    for enc, table in feats.items():
        idx = pd.DataFrame({"sha1": list(table), "path": list(table)})
        cache.write(enc, idx, np.stack(list(table.values())).astype(np.float32), {}, root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FLAG_FEATURES", str(root))
        bank._load.cache_clear()
        train = rows[rows.identity < f"id{N_TRAIN_ID:02d}"].reset_index(drop=True)
        held = rows[rows.identity >= f"id{N_TRAIN_ID:02d}"].reset_index(drop=True)
        head = fit_head(train, CFG)
        gender = dict(zip(rows.face_sha1, rows.gender, strict=True))
        gender.update(zip(rows.voice_sha1, rows.gender, strict=True))
        noise = dict(zip(gender, rng.uniform(0, 0.08, len(gender)), strict=True))
        uncertain = {held.face_sha1.iloc[0], held.face_sha1.iloc[7]}

        def attrs(modality, sha1s):
            out = []
            for s in sha1s:
                p = 0.95 - noise[s] if gender[s] == "m" else 0.05 + noise[s]
                out.append(0.5 if s in uncertain else p)
            return np.array(out)

        yield {"rows": rows, "train": train, "held": held, "head": head, "attrs": attrs,
               "root": root}  # fmt: skip
        bank._load.cache_clear()


def _trial_list(held: pd.DataFrame, n: int = 40, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    v = held.voice_sha1.to_numpy()[rng.integers(0, len(held), n)]
    f = held.face_sha1.to_numpy()[rng.integers(0, len(held), n)]
    return pd.DataFrame({"pair_id": [f"t{k}" for k in range(n)], "voice_sha1": v, "face_sha1": f})


TRAIN_ONLY = [
    ["cosine"],
    ["neg_l2"],
    ["cosine", "as_norm_train_cohort:k=5"],
    ["neg_l2", "as_norm_train_cohort"],
    ["gender_mismatch_penalty"],
    ["per_gender_znorm"],
    ["remove_gender_direction"],
    [
        "remove_gender_direction",
        "cosine",
        "as_norm_train_cohort:k=5",
        "gender_mismatch_penalty:w=0.3",
        "per_gender_znorm",
    ],
]
TIER_A_PIPES = [
    ["per_list_whiten"],
    ["per_list_whiten:whiten=true:shrinkage=0.3"],
    ["neighbour_smoothing:k=3:tau=0.0"],
    ["as_norm_list_cohort:k=5"],
    ["per_gender_znorm:stats=list"],
    [
        "per_list_whiten:whiten=true",
        "remove_gender_direction",
        "neighbour_smoothing:k=3:tau=0.2",
        "neg_l2",
        "as_norm_train_cohort:k=5",
        "as_norm_list_cohort:k=5",
        "gender_mismatch_penalty",
        "per_gender_znorm:stats=train",
        "per_gender_znorm:stats=list",
    ],
]


@pytest.fixture
def tier_a_on(monkeypatch):
    monkeypatch.setattr(config, "TRANSDUCTIVE_TIER_A", True)


def _score(world, steps, pairs, is_gender=False):
    pipe = ScoringPipeline(steps)
    return pipe.score(world["head"], world["train"], pairs, is_gender, world["attrs"])


@pytest.mark.parametrize("steps", TRAIN_ONLY + TIER_A_PIPES, ids=lambda s: ",".join(s))
@pytest.mark.parametrize("is_gender", [False, True])
def test_step_shapes_and_finite(world, tier_a_on, steps, is_gender):
    pairs = _trial_list(world["held"])
    s = _score(world, steps, pairs, is_gender)
    assert s.shape == (len(pairs),) and np.isfinite(s).all()


def test_every_registered_step_is_exercised():
    used = {st.split(":")[0] for p in TRAIN_ONLY + TIER_A_PIPES for st in p}
    assert used == set(REGISTRY)


def test_head_embed_matches_input_hooks(world):
    head, ids = world["head"], world["held"].face_sha1.to_numpy()[:5]
    direct = head.embed("face", ids)
    via = head.embed_inputs("face", head.inputs("face", ids))
    np.testing.assert_allclose(direct, via, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(direct, axis=1), 1.0, rtol=1e-5)
    with pytest.raises(ValueError):
        head.inputs("lips", ids)


@pytest.mark.parametrize("steps", TIER_A_PIPES, ids=lambda s: ",".join(s))
def test_tier_a_refused_when_switch_off(world, monkeypatch, steps):
    monkeypatch.setattr(config, "TRANSDUCTIVE_TIER_A", False)
    pipe = ScoringPipeline(steps)
    assert pipe.tier_a_steps()
    with pytest.raises(TransductiveNotAllowed):
        pipe.score(world["head"], world["train"], _trial_list(world["held"]), False, world["attrs"])
    with pytest.raises(TransductiveNotAllowed):
        PipelineSystem(CFG, pipe).fit(world["train"])


def test_train_only_steps_allowed_with_switch_off(world, monkeypatch):
    monkeypatch.setattr(config, "TRANSDUCTIVE_TIER_A", False)
    for steps in TRAIN_ONLY:
        assert not ScoringPipeline(steps).tier_a_steps()
        _score(world, steps, _trial_list(world["held"]))
    assert ScoringPipeline(["per_gender_znorm:stats=list"]).steps[-1].tier == TIER_A


def test_gender_penalty_noop_on_gender_lists(world):
    pairs = _trial_list(world["held"])
    base = _score(world, ["cosine"], pairs, True)
    pen = _score(world, ["cosine", "gender_mismatch_penalty:w=0.5"], pairs, True)
    np.testing.assert_array_equal(base, pen)
    std_base = _score(world, ["cosine"], pairs, False)
    std_pen = _score(world, ["cosine", "gender_mismatch_penalty:w=0.5"], pairs, False)
    assert not np.allclose(std_base, std_pen)
    assert (std_pen <= std_base + 1e-12).all()


def test_per_gender_znorm_zero_mean_per_subgroup(world, tier_a_on):
    held = world["held"]
    faces, voices = held.face_sha1.unique(), held.voice_sha1.unique()
    grid = pd.MultiIndex.from_product([faces, voices]).to_frame(index=False)
    pairs = pd.DataFrame(
        {
            "pair_id": [f"g{k}" for k in range(len(grid))],
            "face_sha1": grid[0],
            "voice_sha1": grid[1],
        }
    )
    s = _score(world, ["cosine", "per_gender_znorm:stats=list"], pairs)
    p = world["attrs"]("face", pairs.face_sha1)
    groups = np.where(p > 0.9, "m", np.where(p < 0.1, "f", "u"))
    for g in ("m", "f", "u"):
        sel = s[groups == g]
        assert len(sel) > 0
        assert abs(sel.mean()) < 1e-8 and abs(sel.std() - 1) < 1e-8


def test_pipeline_roundtrip_serialisation(tmp_path):
    pipe = ScoringPipeline(
        ["remove_gender_direction:C=0.5", "neg_l2", "as_norm_train_cohort:k=40", "per_gender_znorm"]
    )
    assert ScoringPipeline.from_dict(pipe.to_dict()) == pipe
    assert ScoringPipeline.from_yaml(pipe.to_yaml()) == pipe
    path = tmp_path / "pipe.yaml"
    pipe.to_yaml(path)
    assert ScoringPipeline.from_yaml(path) == pipe
    assert ScoringPipeline.from_yaml(str(path)) == pipe
    assert ScoringPipeline.parse(pipe.label()) == pipe
    assert pipe.steps[2].params == {"k": 40}


def test_pipeline_order_and_validation():
    assert [s.name for s in ScoringPipeline(["as_norm_train_cohort"]).steps] == [
        "cosine",
        "as_norm_train_cohort",
    ]
    assert ScoringPipeline([]).label() == "cosine"
    with pytest.raises(ValueError):
        ScoringPipeline(["cosine", "remove_gender_direction"])
    with pytest.raises(ValueError):
        ScoringPipeline(["cosine", "neg_l2"])
    with pytest.raises(ValueError):
        ScoringPipeline(["neighbour_smoothing", "per_list_whiten"])
    with pytest.raises(ValueError):
        ScoringPipeline(["no_such_step"])
    with pytest.raises(ValueError):
        ScoringPipeline(["as_norm_train_cohort:q=3"])


@pytest.mark.parametrize("steps", TRAIN_ONLY + TIER_A_PIPES, ids=lambda s: ",".join(s))
def test_tier_b_guard_pairing_of_other_trials_is_irrelevant(world, tier_a_on, steps):
    """Formal Tier B check: shuffling which face goes with which voice in the OTHER trials of the
    list (same sets of unique files) must not change a trial's score."""
    pairs = _trial_list(world["held"], n=50, seed=3)
    ref = _score(world, steps, pairs)
    rng = np.random.default_rng(7)
    for target in (0, 17, 49):
        others = np.flatnonzero(np.arange(len(pairs)) != target)
        shuffled = pairs.copy()
        shuffled.loc[others, "face_sha1"] = pairs.face_sha1.to_numpy()[rng.permutation(others)]
        assert set(shuffled.face_sha1) == set(pairs.face_sha1)
        got = _score(world, steps, shuffled)
        np.testing.assert_allclose(got[target], ref[target], rtol=1e-9, atol=1e-9)


def test_gender_from_pair_id():
    assert gender_from_pair_id(pd.DataFrame({"pair_id": ["f0/Gen-En#00001"]}))
    assert not gender_from_pair_id(pd.DataFrame({"pair_id": ["f1/Std-Un#00002"]}))
    with pytest.raises(ValueError):
        gender_from_pair_id(pd.DataFrame({"pair_id": ["abc"]}))


def test_ablation_variants():
    names = [
        (k, p.label()) for k, p in variants(["cosine", "as_norm_train_cohort", "per_gender_znorm"])
    ]
    assert ("cumulative", "cosine") in names
    assert ("cumulative", "cosine,as_norm_train_cohort,per_gender_znorm") in names
    assert ("without as_norm_train_cohort", "cosine,per_gender_znorm") in names
    # leaving out the base step falls back to cosine: identical to the full pipeline, deduplicated
    assert len({lab for _, lab in names}) == len(names)


def test_ablation_end_to_end(world, tmp_path):
    rows = world["rows"]
    ids = sorted(rows.identity.unique())
    folds = [ids[:3] + ids[6:9], ids[3:6] + ids[9:]]
    table = ablate(
        CFG,
        ["cosine", "as_norm_train_cohort:k=3", "gender_mismatch_penalty"],
        rows,
        folds,
        attrs=world["attrs"],
        n_boot=10,
    )
    assert len(table) >= 4
    assert np.isfinite(table[["Std-En", "Gen-En", "overall"]].to_numpy()).all()
    assert table["Std-Un"].isna().all()
    path = write_report(table, {"utc": "t", "config": "synthetic"}, tmp_path)
    text = path.read_text()
    assert "Std-En" in text and "as_norm_train_cohort" in text and "—" not in text


def test_remove_gender_direction_only_on_gender_lists(world):
    pairs = _trial_list(world["held"])
    gated = "remove_gender_direction:only_gender_lists=true"
    std_plain = _score(world, ["cosine"], pairs, is_gender=False)
    std_gated = _score(world, [gated, "cosine"], pairs, is_gender=False)
    np.testing.assert_allclose(std_gated, std_plain)
    gen_plain = _score(world, ["cosine"], pairs, is_gender=True)
    gen_gated = _score(world, [gated, "cosine"], pairs, is_gender=True)
    gen_always = _score(world, ["remove_gender_direction", "cosine"], pairs, is_gender=True)
    np.testing.assert_allclose(gen_gated, gen_always)
    assert not np.allclose(gen_gated, gen_plain)
