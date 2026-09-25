from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from flag.config import LIST_KEYS, get_paths


def _wav(path: Path, seconds: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(16000 * seconds), dtype=np.int16).tobytes())


def _jpg(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


@pytest.fixture
def tiny_data(tmp_path, monkeypatch) -> Path:
    """Miniature dataset with the real (doubly nested) layout."""
    root = tmp_path / "Dataset"
    tl = root / "train_set" / "train_set" / "train_set"
    lines = []
    for i, (ident, cls) in enumerate([("id001", 0), ("id001", 0), ("id002", 1)]):
        v, f = f"voices/English/{ident}/{i:05d}.wav", f"faces/English/{ident}/{i:05d}.jpg"
        _wav(tl / v)
        _jpg(tl / f, f"face{i}".encode())
        lines.append(f"p{i} 1 {v} {f} {ident} {cls}")
    (tl / "train_English.txt").write_text("\n".join(lines) + "\n")
    feats = root / "train_set" / "train_set" / "features"
    (feats / "faces").mkdir(parents=True)
    (feats / "faces" / "train_English_faces.csv").write_text("")
    (root / "meta_file_train_set.csv").write_text("id001,f\nid002,m\n")
    dev = root / "dev_set" / "dev_set"
    for track, lang in LIST_KEYS:
        base = dev / track
        rows = []
        for i in range(2):
            v, f = f"{lang}_test/voices/{i:05d}.wav", f"{lang}_test/faces/{i:05d}.jpg"
            _wav(base / v)
            _jpg(base / f, b"shared" if i == 0 else f"{track}{lang}".encode())
            rows.append(f"{track[:2]}{lang[:2]}{i} {v} {f}")
        (base / f"{lang}_test.txt").write_text("\n".join(rows) + "\n\n")
    monkeypatch.setenv("FLAG_DATA", str(root))
    monkeypatch.setenv("FLAG_WORK", str(tmp_path / "work"))
    monkeypatch.delenv("FLAG_GENDER_META", raising=False)
    return root


def real_data_available() -> bool:
    try:
        paths = get_paths()
    except FileNotFoundError:
        return False
    return (paths.work / "index.parquet").exists()
