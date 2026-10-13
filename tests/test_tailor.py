"""tailor: segment quantisation, batching, zip manifests, part store round trip (no GPU needed)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tailor")

from tailor import extract, paths, sources  # noqa: E402
from tailor.encoders import groups_by_len, l2n, sorted_batches  # noqa: E402
from tailor.media import QUANTUM, quantise  # noqa: E402


def test_quantise_trims_centre_to_multiple_of_quantum():
    y = np.arange(QUANTUM * 3 + 250, dtype=np.float32)
    q = quantise(y)
    assert len(q) == QUANTUM * 3
    assert q[0] == 125  # (250 // 2) samples dropped at the start
    assert quantise(y[: QUANTUM * 2]).shape[0] == QUANTUM * 2  # already a multiple: unchanged
    short = y[:100]
    assert len(quantise(short)) == 100  # shorter than one quantum: kept whole


def test_groups_by_len_covers_every_index_once_and_groups_equal_lengths():
    lengths = [3, 5, 3, 3, 5, 7] + [3] * 40
    groups = groups_by_len(lengths)
    flat = sorted(i for g in groups for i in g)
    assert flat == list(range(len(lengths)))
    for g in groups:
        assert len({lengths[i] for i in g}) == 1
        assert len(g) <= 32


def test_sorted_batches_are_length_sorted_and_complete():
    lengths = [9, 1, 5, 3, 7, 2]
    b = sorted_batches(lengths, 4)
    assert sorted(i for g in b for i in g) == list(range(6))
    assert [lengths[i] for i in b[0]] == [1, 2, 3, 5]


def test_sorted_batches_respect_padded_budget():
    lengths = [10, 10, 10, 50, 50, 100]
    b = sorted_batches(lengths, 8, max_padded=100)
    assert sorted(i for g in b for i in g) == list(range(6))
    for g in b:
        assert len(g) == 1 or len(g) * max(lengths[i] for i in g) <= 100


def test_l2n_rows_have_unit_norm():
    x = l2n(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(x[0]), 1.0)
    assert np.all(np.isfinite(x))


def test_aug_kind_from_path():
    from pathlib import PurePosixPath

    assert sources._aug_kind(PurePosixPath("blur/English/id001/00185.jpg")) == "blur"
    assert sources._aug_kind(PurePosixPath("speed_09/English/id001/00185.wav")) == "speed_09"


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setenv("TAILOR_DATA", str(tmp_path))
    return tmp_path


def test_vox2_manifest_from_zip(tmp_data):
    z = paths.raw() / "vox2" / "vox2_test_mp4.zip"
    z.parent.mkdir(parents=True)
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("mp4/id00017/abc/00001.mp4", b"x")
        zf.writestr("mp4/id00017/abc/00002.mp4", b"y")
        zf.writestr("mp4/id00018/def/00001.mp4", b"z")
        zf.writestr("mp4/readme.txt", b"")
    m = sources.build("vox2test")
    assert list(m.uid) == ["mp4/id00017/abc/00001.mp4", "mp4/id00017/abc/00002.mp4", "mp4/id00018/def/00001.mp4"]
    assert set(m.modality) == {"av"}
    assert m.external.all()
    assert list(m.identity) == ["vox2test_id00017", "vox2test_id00017", "vox2test_id00018"]


def test_mav_manifest_identity_and_modality(tmp_data):
    z = paths.raw() / "mavceleb" / "mavceleb_v3_tran.zip"
    z.parent.mkdir(parents=True)
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("faces/id0001/English/vidA/000000025.jpg", b"x")
        zf.writestr("voices/id0001/German/vidB/00005.wav", b"y")
    m = sources.build("mavv3").set_index("uid")
    assert m.loc["faces/id0001/English/vidA/000000025.jpg", "modality"] == "face"
    assert m.loc["voices/id0001/German/vidB/00005.wav", "modality"] == "voice"
    assert set(m.identity) == {"mavv3_id0001"}
    assert set(m.lang_folder) == {"English", "German"}


def _fake_part(store, uids, sha, which, nwin=(1, 2)):
    if which == "face":
        rows = [{"uid": u, "sha1": x, "img_h": 1, "img_w": 1, "n_frames": 0, "aligned": True} for u, x in zip(uids, sha)]
        out = {"facenet": (np.arange(len(uids) * 4, dtype=np.float32).reshape(len(uids), 4), [])}
    else:
        rows = [{"uid": u, "sha1": x, "dur": 1.0, "speech": 1.0, "n_win": k, "lid": "", "p_bn": 0.0, "shift": ""}
                for u, x, k in zip(uids, sha, nwin)]
        out = {"wespeaker_r293": (np.ones((len(uids), 3), np.float32), [np.full((k, 3), i, np.float32) for i, k in enumerate(nwin)])}
    store.write(rows, out, [], [], uids)


def test_part_store_resume_and_finalize_dedups_by_sha1(tmp_data):
    root = paths.features("unit")
    for which in ("face", "voice"):
        store = extract.PartStore(root, which)
        _fake_part(store, ["a", "b"], ["s1", "s2"], which)
        _fake_part(store, ["c", "d"], ["s3", "s1"], which)  # "d" has the same content as "a"
        assert store.done_uids() == {"a", "b", "c", "d"}
    (root / "encoders_meta_face.json").write_text(json.dumps({"facenet": {"checkpoint": "t"}}))
    manifest = pd.DataFrame({"uid": list("abcd"), "modality": "av", "loader": "zip", "ref": list("abcd"),
                             "container": "", "sha1": "", "external": False, "identity": ["x", "x", "y", "x"]})
    rep = extract.finalize("unit", manifest)
    assert rep["face_unique_sha1"] == 3 and rep["facenet_rows"] == 3 and rep["wespeaker_r293_rows"] == 3
    from flag.features import cache

    idx, emb, meta = cache.read("facenet", root)
    assert list(idx.sha1) == ["s1", "s2", "s3"] and list(idx.identity) == ["x", "x", "y"]
    assert emb.shape == (3, 4) and meta["checkpoint"] == "t" and meta["source"] == "unit"
    w = np.load(root / "wespeaker_r293" / "windows.npy")
    assert len(w) == len(pd.read_parquet(root / "wespeaker_r293" / "windows.parquet")) == 1 + 2 + 1  # d dropped


def test_is_bengali():
    assert extract.is_bengali("bn: Bengali") and not extract.is_bengali("en: English")


def test_finalize_removes_lid_dropped_items_from_both_passes(tmp_data):
    root = paths.features("unit2")
    fs, vs = extract.PartStore(root, "face"), extract.PartStore(root, "voice")
    _fake_part(fs, ["a", "b", "c"], ["s1", "s2", "s3"], "face", nwin=(1, 1, 1))
    _fake_part(vs, ["a", "c"], ["s1", "s3"], "voice", nwin=(2, 3))
    vs.write([], {}, [{"uid": "b", "sha1": "s2", "lid": "bn: Bengali", "p_bn": 0.9}], [], ["b"])
    manifest = pd.DataFrame({"uid": list("abc"), "modality": "av", "loader": "zip", "ref": list("abc"),
                             "container": "", "sha1": "", "external": True, "identity": "x"})
    rep = extract.finalize("unit2", manifest)
    assert rep["face_items"] == 2 and rep["voice_items"] == 2 and rep["dropped"] == 1
    from flag.features import cache

    idx, emb, _ = cache.read("facenet", root)
    assert list(idx.sha1) == ["s1", "s3"]
    assert np.allclose(emb[1], np.arange(8, 12))  # row of "c", not of the dropped "b"
    wp = pd.read_parquet(root / "wespeaker_r293" / "windows.parquet")
    assert list(wp.sha1) == ["s1", "s1", "s3", "s3", "s3"]


def test_finalize_refuses_external_source_without_complete_lid(tmp_data):
    root = paths.features("unit3")
    _fake_part(extract.PartStore(root, "face"), ["a"], ["s1"], "face", nwin=(1,))
    manifest = pd.DataFrame({"uid": ["a"], "modality": "av", "loader": "zip", "ref": ["a"],
                             "container": "", "sha1": "", "external": True})
    with pytest.raises(RuntimeError, match="language ID"):
        extract.finalize("unit3", manifest)


def test_finalize_ignores_discarded_encoders_in_old_parts(tmp_data):
    root = paths.features("unit4")
    store = extract.PartStore(root, "face")
    rows = [{"uid": "a", "sha1": "s1", "img_h": 1, "img_w": 1, "n_frames": 0, "aligned": True}]
    store.write(rows, {"facenet": (np.ones((1, 4), np.float32), []), "vggface_fc7": (np.ones((1, 8), np.float32), [])}, [], [], ["a"])
    manifest = pd.DataFrame({"uid": ["a"], "modality": "face", "loader": "file", "ref": ["a"],
                             "container": "", "sha1": "", "external": False})
    rep = extract.finalize("unit4", manifest)
    assert "facenet_rows" in rep and "vggface_fc7_rows" not in rep
    assert not (root / "vggface_fc7").exists()


def test_finalize_includes_attribute_passes(tmp_data):
    root = paths.features("unit5")
    rows = [{"uid": "a", "sha1": "s1", "dur": 1.0, "img_h": 0, "img_w": 0}]
    extract.PartStore(root, "vattr").write(rows, {"audeering_age_gender": (np.ones((1, 4), np.float32), [])}, [], [], ["a"])
    extract.PartStore(root, "fattr").write(rows, {"mivolo_v2": (np.ones((1, 2), np.float32), [])}, [], [], ["a"])
    manifest = pd.DataFrame({"uid": ["a"], "modality": "av", "loader": "zip", "ref": ["a"],
                             "container": "", "sha1": "", "external": False})
    rep = extract.finalize("unit5", manifest)
    assert rep["audeering_age_gender_rows"] == 1 and rep["mivolo_v2_rows"] == 1
    assert (root / "items_vattr.parquet").exists() and (root / "items_fattr.parquet").exists()


def test_attribute_pass_refuses_external_source_before_lid(tmp_data):
    import types

    root = paths.features("unit6")
    root.mkdir(parents=True)
    manifest = pd.DataFrame({"uid": ["a"], "modality": "av", "loader": "zip", "ref": ["a"],
                             "container": "", "sha1": "", "external": True})
    a = types.SimpleNamespace(workers=1, batch=4, part=4, inflight=4)
    with pytest.raises(RuntimeError, match="language ID"):
        extract.run_pass("unit6", "vattr", manifest, a, lambda m: None)


def test_english_sampling_rule_is_deterministic_and_about_10_percent():
    import hashlib

    frac = extract.english_fraction("vox2dev_3")
    assert frac == 0.10 and extract.english_fraction("mavv1") is None
    hs = [hashlib.sha1(str(i).encode()).hexdigest() for i in range(20000)]
    kept = sum(extract.keep_english(h, frac) for h in hs)
    assert 1800 < kept < 2200
    assert all(extract.keep_english(h, frac) == extract.keep_english(h, frac) for h in hs[:50])
    assert extract.is_english("en: English") and not extract.is_english("hi: Hindi")
    assert extract.is_english("cy: Welsh")  # accented English mislabelled by VoxLingua107


def test_sampled_out_uses_lid_labels_of_done_voice_parts(tmp_data):
    root = paths.features("vox2dev_9")
    rows = [{"uid": f"u{i}", "sha1": f"{i:08x}" + "0" * 32, "dur": 1.0, "speech": 1.0, "n_win": 1,
             "lid": "en: English" if i < 6 else "hi: Hindi", "p_bn": 0.0, "shift": ""} for i in range(8)]
    extract.PartStore(root, "voice").write(rows, {"wespeaker_r293": (np.ones((8, 3), np.float32), [np.ones((1, 3), np.float32)] * 8)}, [], [], [r["uid"] for r in rows])
    gone = extract.sampled_out("vox2dev_9", root)
    assert gone <= {f"u{i}" for i in range(6)} and not any(u in gone for u in ("u6", "u7"))


def test_dropped_parquet_lists_every_removed_item_with_a_reason(tmp_data):
    root = paths.features("vox2dev_8")
    rows = [{"uid": f"u{i}", "sha1": f"{i:08x}" + "0" * 32, "dur": 1.0, "speech": 1.0, "n_win": 1,
             "lid": "en: English", "p_bn": 0.0, "shift": ""} for i in range(4)]
    vs = extract.PartStore(root, "voice")
    vs.write(rows, {"wespeaker_r293": (np.ones((4, 3), np.float32), [np.ones((1, 3), np.float32)] * 4)}, [], [], [r["uid"] for r in rows])
    vs.write([], {}, [{"uid": "b", "sha1": "f" * 40, "lid": "bn: Bengali", "p_bn": 0.9}], [], ["b"])
    manifest = pd.DataFrame({"uid": [r["uid"] for r in rows] + ["b"], "modality": "av", "loader": "zip",
                             "ref": "x", "container": "", "sha1": "", "external": True})
    extract.finalize("vox2dev_8", manifest)
    d = pd.read_parquet(root / "dropped.parquet")
    assert d.reason.notna().all() and (d.set_index("uid").loc["b", "reason"] == "bengali_lid")
    gone = extract.sampled_out("vox2dev_8", root)
    assert set(d.uid[d.reason == "english_sampled"]) == gone
