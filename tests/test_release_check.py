from __future__ import annotations

from pathlib import Path

from flag.release_check import main, scan

USER = "real" + "user"  # built at runtime so this file never matches the slug rule itself
SLUG = USER + "/" + "flag27-code"


def _write(root: Path, rel: str, text: str | bytes) -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        p.write_bytes(text)
    else:
        p.write_text(text, encoding="utf-8")
    return rel


def _rules(findings) -> set[tuple[str, str]]:
    return {(f.path, f.rule) for f in findings}


def test_clean_tree_has_no_findings(tmp_path):
    files = [
        _write(tmp_path, "src/flag/x.py", "GENDER = 'meta_file_train_set.csv'\n"),
        _write(tmp_path, "ledger.csv", "sub_id,dev_overall\np001,30.1\n"),
        _write(tmp_path, "docs/gpu_budget.csv", "utc,state\n2026,complete\n"),
        _write(tmp_path, "empty.csv", "a,b\n"),
        _write(tmp_path, "tests/test_k.py", "assert ref == 'someone/flag27-code'\n"),
        _write(tmp_path, "req.txt", "# see runs/kaggle_out/flag27-smoke/smoke.json\n"),
    ]
    assert scan(files, tmp_path) == []


def test_flags_dataset_folder_and_gender_metadata(tmp_path):
    files = [
        _write(tmp_path, "dataset/meta_file_train_set.csv", "id001,f\nid002,m\n"),
        _write(tmp_path, "dataset/drive_link.txt", "meta_file_train_set.csv: https://x\n"),
        _write(tmp_path, "Dataset/dev_set/a.txt", "x"),
    ]
    got = _rules(scan(files, tmp_path))
    assert ("dataset/meta_file_train_set.csv", "dataset") in got
    assert ("dataset/meta_file_train_set.csv", "gender-meta") in got
    assert ("dataset/meta_file_train_set.csv", "data-file") in got
    assert ("dataset/drive_link.txt", "dataset") in got
    assert ("dataset/drive_link.txt", "gender-meta") in got
    assert ("Dataset/dev_set/a.txt", "dataset") in got


def test_flags_data_files_and_csv_outside_allowlist(tmp_path):
    files = [
        _write(tmp_path, "features/emb.npy", b"\x93NUMPY\0\0"),
        _write(tmp_path, "data/index.parquet", b"PAR1\0"),
        _write(tmp_path, "model.pt", b"\0"),
        _write(tmp_path, "subs/x.zip", b"PK\0"),
        _write(tmp_path, "runs/r/cv.csv", "fold,Std-En\n0,30\n"),
        _write(tmp_path, "docs/sub/deep.csv", "a\n1\n"),
    ]
    got = {p for p, r in _rules(scan(files, tmp_path)) if r == "data-file"}
    assert got == set(files)


def test_flags_private_slug_kaggle_json_and_secrets(tmp_path):
    hf = "hf_" + "A" * 34
    kaggle_key = '{"username": "u", "key": "' + "0123456789abcdef" * 2 + '"}'
    files = [
        _write(tmp_path, "docs/kaggle_jobs.csv", f"utc,kernel\n2026,{SLUG}\n"),
        _write(tmp_path, "notes.md", f"see {SLUG}\n"),
        _write(tmp_path, "cfg/kaggle.json", kaggle_key),
        _write(tmp_path, "src/a.py", f"TOKEN = '{hf}'\n"),
        _write(tmp_path, "src/b.py", "api_key = '" + "x" * 24 + "'\n"),
    ]
    got = _rules(scan(files, tmp_path))
    assert ("docs/kaggle_jobs.csv", "kaggle-slug") in got
    assert ("notes.md", "kaggle-slug") in got
    assert ("cfg/kaggle.json", "kaggle-json") in got
    assert ("cfg/kaggle.json", "secret") in got
    assert ("src/a.py", "secret") in got
    assert ("src/b.py", "secret") in got


def test_binary_files_are_not_content_scanned(tmp_path):
    files = [_write(tmp_path, "img.jpg", b"\xff\xd8\0" + SLUG.encode())]
    assert scan(files, tmp_path) == []


def test_main_exit_code(tmp_path, monkeypatch, capsys):
    import flag.release_check as rc

    _write(tmp_path, "ok.py", "x = 1\n")
    monkeypatch.setattr(rc, "tracked_files", lambda root: ["ok.py"])
    assert main(["--root", str(tmp_path)]) == 0
    _write(tmp_path, "dataset/drive_link.txt", "link")
    monkeypatch.setattr(rc, "tracked_files", lambda root: ["ok.py", "dataset/drive_link.txt"])
    assert main(["--root", str(tmp_path)]) == 1
    assert "dataset/drive_link.txt" in capsys.readouterr().out
