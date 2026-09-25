import pytest

from flag.config import get_paths
from flag.data.index import build_index, files_table, parse_dev_line, parse_train_line


def test_parse_train_line():
    r = parse_train_line(
        "yXceFNU4 1 voices/English/id028/00000.wav faces/English/id028/00000.jpg id028 61"
    )
    assert r == {
        "pair_id": "yXceFNU4",
        "voice": "voices/English/id028/00000.wav",
        "face": "faces/English/id028/00000.jpg",
        "identity": "id028",
        "class_idx": 61,
    }


def test_parse_train_line_rejects_negative_or_short():
    with pytest.raises(ValueError):
        parse_train_line("x 0 v.wav f.jpg id001 0")
    with pytest.raises(ValueError):
        parse_train_line("x 1 v.wav f.jpg")


def test_parse_dev_line():
    assert parse_dev_line(
        "nPjb2kXL English_test/voices/00000.wav English_test/faces/00000.jpg\n"
    ) == {
        "pair_id": "nPjb2kXL",
        "voice": "English_test/voices/00000.wav",
        "face": "English_test/faces/00000.jpg",
    }
    with pytest.raises(ValueError):
        parse_dev_line("a b")


def test_paths_resolve_nested_layout(tiny_data):
    p = get_paths()
    assert p.train_list.name == "train_English.txt" and p.train_list.exists()
    assert p.dev_list("gender", "Bangla").exists()
    assert p.gender_meta.exists()


def test_build_index(tiny_data):
    idx = build_index(get_paths())
    assert len(idx) == 3 + 4 * 2  # blank trailing lines are skipped
    tr = idx[idx.split == "train"]
    assert tr.gender.tolist() == ["f", "f", "m"]
    assert tr.class_idx.tolist() == [0, 0, 1]
    dev = idx[idx.split == "dev"]
    assert (dev.row_in_list.groupby([dev.track, dev.lang]).max() == 1).all()
    # the same file content in four lists shares one sha1 but keeps four paths
    shared = dev[dev.row_in_list == 0]
    assert shared.face_sha1.nunique() == 1 and shared.face_path.nunique() == 4
    faces = files_table(idx, "face")
    assert faces.path.is_unique


def test_build_index_fails_on_missing_file(tiny_data):
    (tiny_data / "dev_set/dev_set/gender/English_test/faces/00001.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        build_index(get_paths())
