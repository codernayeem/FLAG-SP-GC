import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flag import config, ledger
from flag.config import LIST_KEYS, submission_filename
from flag.eval_phase import check, lists, manifest, pipeline
from flag.eval_phase.__main__ import main as cli
from flag.features import cache
from flag.submit import list_order, write_zip


def _dev_root(tiny_data: Path) -> Path:
    return tiny_data / "dev_set"


def _run_dir(tmp_path: Path, dev_root: Path, seed: int = 0) -> Path:
    idx = lists.index_lists(dev_root, split="dev")
    rng = np.random.default_rng(seed)
    d = tmp_path / "runs" / f"run{seed}"
    d.mkdir(parents=True)
    idx[["track", "lang", "pair_id"]].assign(similarity=rng.normal(size=len(idx))).to_parquet(
        d / "dev_scores.parquet", index=False
    )
    (d / "config.yaml").write_text("face_encoders: [enc_f]\nvoice_encoders: [enc_v]\n")
    return d


def _copy_lists(src: Path, dst: Path) -> Path:
    import shutil

    shutil.copytree(lists.list_root(src), dst)
    return dst


def test_index_lists_reads_nested_root(tiny_data):
    idx = lists.index_lists(_dev_root(tiny_data), split="eval")
    assert len(idx) == 8 and set(idx.split) == {"eval"}
    assert idx.face_sha1.notna().all()
    assert list_order(idx, "eval")[("gender", "Bangla")] == ["geBa0", "geBa1"]


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda b: (b / "gender" / "Bangla_test.txt").unlink(), "missing lists"),
        (lambda b: (b / "gender" / "Hindi_test.txt").write_text("x a b\n"), "unexpected"),
        (lambda b: (b / "gender" / "English_test.txt").write_text("p1 a b c\n"), "fields"),
        (
            lambda b: (b / "gender" / "English_test.txt").write_text(
                "d English_test/voices/00000.wav English_test/faces/00000.jpg\n" * 2
            ),
            "duplicate",
        ),
        (lambda b: (b / "gender" / "English_test.txt").write_text("d v.wav f.jpg\n"), "missing"),
        (lambda b: (b / "gender" / "English_test.txt").write_text("\n"), "empty"),
    ],
)
def test_schema_changes_fail_loudly(tiny_data, tmp_path, mutate, match):
    base = _copy_lists(_dev_root(tiny_data), tmp_path / "ev")
    mutate(base)
    with pytest.raises(lists.ListSchemaError, match=match):
        lists.index_lists(base)


def test_missing_root_fails(tmp_path):
    with pytest.raises(lists.ListSchemaError):
        lists.index_lists(tmp_path / "nowhere")


def test_new_files_and_kaggle_command(tiny_data, tmp_path):
    idx = lists.index_lists(_dev_root(tiny_data))
    feat = tmp_path / "features"
    known = idx.face_sha1.iloc[:1].tolist()
    cache.write("enc_f", pd.DataFrame({"sha1": known, "path": ["x"]}), np.ones((1, 2)), {}, feat)
    new = lists.new_files(idx, "face", ["enc_f"], feat)
    assert set(known).isdisjoint(new.face_sha1)
    assert new.face_sha1.nunique() == idx.face_sha1.nunique() - 1
    cmds = lists.kaggle_commands(
        {"face": new, "voice": idx.iloc[0:0]},
        {"face": ["enc_f"], "voice": ["enc_v"]},
        {"face": Path("subs/new_faces.parquet"), "voice": Path("v.parquet")},
    )
    assert cmds == [
        "python -m flag.kaggle.push eval-faces --module flag.jobs.extract_faces --gpu t4 -- "
        "--index subs/new_faces.parquet --encoders enc_f"
    ]


def test_freeze_verifies_hashes(tiny_data, tmp_path):
    run = _run_dir(tmp_path, _dev_root(tiny_data))
    idx_path = tmp_path / "idx.parquet"
    lists.index_lists(_dev_root(tiny_data), split="dev").to_parquet(idx_path)
    out = tmp_path / "m.json"
    m = manifest.freeze([run], idx_path, out)
    assert m["encoders"] == {"face": ["enc_f"], "voice": ["enc_v"]}
    assert "dev_scores.parquet" in m["runs"][0]["files"]
    manifest.load(out)
    (run / "config.yaml").write_text("tampered\n")
    with pytest.raises(manifest.ManifestError, match="changed"):
        manifest.load(out)


def test_precomputed_backend_refuses_unseen_content(tiny_data, tmp_path):
    run = _run_dir(tmp_path, _dev_root(tiny_data))
    idx = lists.index_lists(_dev_root(tiny_data), split="dev")
    idx_path = tmp_path / "idx.parquet"
    idx.to_parquet(idx_path)
    m = manifest.freeze([run], idx_path, tmp_path / "m.json")
    backend = manifest.load_backend(m)
    by_list = pipeline._by_list(idx)
    by_list[("gender", "English")] = by_list[("gender", "English")].assign(face_sha1="unseen")
    with pytest.raises(KeyError, match="no precomputed"):
        backend(by_list)


def test_dry_run_reproduces_dev_zip(tiny_data, tmp_path):
    run = _run_dir(tmp_path, _dev_root(tiny_data))
    out = pipeline.dry_run(_dev_root(tiny_data), run, tmp_path / "dry", seed=3)
    id_map = pd.read_csv(out["id_map"])
    assert len(id_map) == 8 and not (id_map.dev_pair_id == id_map.eval_pair_id).any()
    eval_ids = zipfile.ZipFile(out["eval_zip"]).read("gender/" + submission_filename("English"))
    assert b"ev_gender_English_" in eval_ids


def test_dry_run_detects_mismatch(tiny_data, tmp_path, monkeypatch):
    run = _run_dir(tmp_path, _dev_root(tiny_data))
    real = pipeline.write_zip

    def skewed(scores, out_path, order, **kw):
        if "dry_run" in Path(out_path).name:
            scores = {k: s + 1e-3 for k, s in scores.items()}
        return real(scores, out_path, order, **kw)

    monkeypatch.setattr(pipeline, "write_zip", skewed)
    with pytest.raises(AssertionError, match="differ"):
        pipeline.dry_run(_dev_root(tiny_data), run, tmp_path / "dry")


def test_dry_run_cli(tiny_data, tmp_path):
    run = _run_dir(tmp_path, _dev_root(tiny_data))
    argv = ["dry-run", "--dev-root", str(_dev_root(tiny_data)), "--run", str(run)]
    assert cli(argv + ["--work", str(tmp_path / "w")]) == 0


def _direction_rows(tmp_path: Path, ledger_path: Path, asis_eer: float, neg_eer: float) -> None:
    order = {k: [f"p{i}" for i in range(20)] for k in LIST_KEYS}
    rng = np.random.default_rng(0)
    for name, eer in (("day1_baseline_asis.zip", asis_eer), ("day1_baseline_negated.zip", neg_eer)):
        scores = {k: pd.Series(rng.normal(size=20), index=ids) for k, ids in order.items()}
        z = write_zip(scores, tmp_path / name, order, sign=1)
        sid = ledger.add(str(z), "day-1 direction check", path=ledger_path)
        ledger.result(sid, [eer] * 4, path=ledger_path)


def test_sign_check_against_ledger(tmp_path, monkeypatch):
    lp = tmp_path / "ledger.csv"
    monkeypatch.setattr(config, "SCORE_SIGN", None)
    assert check.check_sign(lp)[0].status == "FAIL"
    monkeypatch.setattr(config, "SCORE_SIGN", 1)
    assert check.check_sign(lp)[0].status == "FAIL"  # no evidence
    _direction_rows(tmp_path, lp, asis_eer=64.0, neg_eer=36.0)
    assert check.inferred_sign(ledger.load(lp)) == 1
    assert check.check_sign(lp)[0].status == "PASS"
    monkeypatch.setattr(config, "SCORE_SIGN", -1)
    assert "implies +1" in check.check_sign(lp)[0].detail


def test_check_contents_and_faces(tmp_path):
    order = {k: ["a", "b", "c"] for k in LIST_KEYS}
    z = write_zip(
        {k: pd.Series([0.1, 0.2, 0.3], index=v) for k, v in order.items()},
        tmp_path / "z.zip",
        order,
        sign=1,
    )
    assert not check.failed(check.check_contents(z, order))
    longer = {**order, ("gender", "Bangla"): ["a", "b", "c", "d"]}
    items = check.check_contents(z, longer)
    assert check.failed(items) and "3 lines vs 4" in str(items)
    swapped = {**order, ("gender", "English"): ["b", "a", "c"]}
    assert "order differs" in str(check.check_contents(z, swapped))
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as zf:
        zf.writestr("no_gender/x.txt", "a 1\n")
    assert check.failed(check.check_contents(tmp_path / "bad.zip", order))
    rep = tmp_path / "faces.json"
    rep.write_text(
        json.dumps({"fallback_rate": {"eval/gender/Bangla": 0.08, "eval/gender/English": 0.01}})
    )
    status = {i.name: i.status for i in check.check_faces(rep)}
    assert status == {
        "face fallback eval/gender/Bangla": "WARN",
        "face fallback eval/gender/English": "PASS",
    }


def test_run_eval_adds_eval_ledger_entry(tiny_data, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SCORE_SIGN", 1)
    lp = tmp_path / "ledger.csv"
    _direction_rows(tmp_path, lp, asis_eer=64.0, neg_eer=36.0)
    dev = _dev_root(tiny_data)
    run = _run_dir(tmp_path, dev)
    idx_path = tmp_path / "idx.parquet"
    lists.index_lists(dev, split="dev").to_parquet(idx_path)
    mpath = tmp_path / "m.json"
    manifest.freeze([run], idx_path, mpath)
    res = pipeline.run_eval(
        dev, mpath, out_dir=tmp_path / "out", name="E1", feat_root=tmp_path / "f", ledger_path=lp
    )
    assert res.sub_id == "e001" and res.new_faces > 0 and len(res.commands) == 2
    row = ledger.load(lp).iloc[-1]
    assert row.phase == "eval" and row.hypothesis.startswith("E1: frozen pipeline")
    assert cli(["check", str(res.zip_path), "--lists", str(dev), "--ledger", str(lp)]) == 0
