"""Checks that need no data: submission format and sign, EER, the track-only rule of the cue weights, the model."""

import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from fvmatch import score as SC
from fvmatch import submit as SU
from fvmatch.model import empty_model
from fvmatch.validate import eer


def test_zip_layout_order_and_sign(tmp_path):
    rows = [(f"p{i}", t, lang, i) for t in ("no_gender", "gender") for lang in ("English", "Bangla") for i in range(3)]
    p = pd.DataFrame(rows, columns=["pair_id", "track", "lang", "row_in_list"]).sample(frac=1, random_state=0)
    sim = np.arange(len(p), dtype=float)
    zp = SU.write_zip(sim, p, tmp_path / "s.zip")
    with zipfile.ZipFile(zp) as zf:
        assert sorted(zf.namelist()) == sorted(f"{t}/sub_score_v4_{lang}_{h}.txt" for t in ("no_gender", "gender")
                                               for lang, h in (("English", "heard"), ("Bangla", "unheard")))
        lines = zf.read("gender/sub_score_v4_Bangla_unheard.txt").decode().splitlines()
    assert [ln.split()[0] for ln in lines] == ["p0", "p1", "p2"]  # list order
    g = p.assign(sim=sim)
    want = -g[(g.track == "gender") & (g.lang == "Bangla")].sort_values("row_in_list").sim.to_numpy()
    assert np.allclose([float(ln.split()[1]) for ln in lines], want)  # lower = same person


def test_eer():
    assert eer(np.array([3.0, 2.0, 1.0, 0.0]), np.array([1, 1, 0, 0])) == 0.0
    assert eer(np.array([0.0, 1.0, 2.0, 3.0]), np.array([1, 1, 0, 0])) == 100.0
    rng = np.random.default_rng(0)
    assert 40 < eer(rng.normal(size=20000), rng.integers(0, 2, 20000)) < 60


def test_cue_weights_depend_on_track_only():
    with pytest.raises(ValueError):
        SC._per_track({"no_gender": 0.1, "English": 0.2}, np.array(["no_gender"]), np.float64)
    w = SC._per_track({"no_gender": 0.06, "gender": 0.0}, np.array(["gender", "no_gender"]), np.float64)
    assert w.tolist() == [0.0, 0.06]


def test_model_shapes():
    cfg = {"model": {"dim": 256, "p_in": 0.7}}
    m = empty_model(cfg, [512, 1024], [256, 192]).eval()
    f, v = m.face(torch.randn(4, 1536)), m.voice(torch.randn(4, 448))
    assert f.shape == (4, 256) and v.shape == (4, 256)
    assert torch.allclose(f.norm(dim=1), torch.ones(4), atol=1e-5)


def test_sweep_variants_change_one_setting():
    import yaml

    from fvmatch import sweep as SW
    from fvmatch.train import load_config

    cfg, sweep = load_config(), yaml.safe_load(open(SW.SWEEP))
    for part in ("train", "score"):
        for name, value in SW.variants(sweep, part):
            c = SW.variant_config(cfg, name, value)
            for k in name.split("+"):
                assert SW.setting(c, k) == value
            assert SW.setting(cfg, name.split("+")[0]) != value  # the system's own value is the base run
    with pytest.raises(KeyError):
        SW.variant_config(cfg, "train.no_such_key", 1)


def test_table_shows_only_swept_values():
    import yaml

    from fvmatch import sweep as SW
    from fvmatch.train import load_config

    cfg, sweep = load_config(), yaml.safe_load(open(SW.SWEEP))
    swept = set(SW.variants(sweep, "train")) | set(SW.variants(sweep, "score"))
    for v in sweep["table"]["rows"]:
        name = "+".join(v["keys"])
        assert len(v["values"]) == 2 and SW.setting(cfg, v["keys"][0]) not in v["values"]
        assert all((name, x) in swept for x in v["values"])
    for v in sweep["table"]["removed"]:
        assert ("+".join(v["keys"]), v["value"]) in swept


def test_list_line_parsing():
    from fvmatch.submit import parse_line

    assert parse_line("ab12 English_valid/voices/00000.wav English_valid/faces/00000.jpg") == (
        "ab12", "English_valid/voices/00000.wav", "English_valid/faces/00000.jpg")
    assert parse_line("ab12 English_valid/voices/00000.wav English_valid/faces 00000.jpg")[2] == \
        "English_valid/faces/00000.jpg"
    with pytest.raises(ValueError):
        parse_line("ab12 only_two")
