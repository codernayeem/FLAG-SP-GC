"""Item manifests: one row per unique media item of a source.

Columns: uid (unique within the source, also the cache `path`), modality ('face' | 'voice' | 'av'),
loader ('file' | 'zip' | 'file_shift'), ref (file path, or zip member), container (zip path or ''),
sha1 ('' when it is computed by the worker from the bytes), external (bool: run language ID),
plus source-specific metadata columns that are carried into the item tables.

Sources:
  challenge          train + dev faces/voices, one row per unique file content (sha1)
  train_shift        train voices degraded with flag.features.voice.degrade (SKT shift set)
  nym_aug_faces      nym_v0 augmented faces (flip / blur / bright), read from augmented_faces.zip
  nym_aug_voices     nym_v0 augmented voices (speed 0.9 / 1.1, noise 20 dB), from the zip
  mavv1, mavv3       MAV-Celeb v1 / v3 train splits (faces jpg + voices wav), from the zips
  vox2test           VoxCeleb2 test mp4, every utterance (face = middle frame, voice = track)
  vox2dev_<k>        VoxCeleb2 dev mp4, every utterance of joined zip vox2_mp4_<k>.zip
  lists_<name>       every file named by FLAG-style list files under a registered folder (eval lists, other test
                     sets, dev dry runs); registry tailor_data/work/list_sources.json, written by tv2.evallists
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

from flag.config import REPO_ROOT
from tailor import paths

COLUMNS = ["uid", "modality", "loader", "ref", "container", "sha1", "external"]


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = ""
    if df.uid.duplicated().any():
        raise ValueError(f"duplicate uids, e.g. {df.uid[df.uid.duplicated()].head(3).tolist()}")
    return df[COLUMNS + [c for c in df.columns if c not in COLUMNS]]


def challenge_index() -> pd.DataFrame:
    from flag.config import get_paths
    from flag.data.index import build_index

    os.environ.setdefault("FLAG_GENDER_META", str(REPO_ROOT / "dataset" / "meta_file_train_set.csv"))
    p = get_paths(paths.raw() / "challenge" / "data")
    cache = paths.data_root() / "work" / "challenge_index.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    idx = build_index(p)
    idx.to_parquet(cache, index=False)
    return idx


def challenge() -> pd.DataFrame:
    idx = challenge_index()
    root = paths.raw() / "challenge" / "data"
    lists = idx.split + "/" + idx.track + "/" + idx.lang
    rows = []
    for mod in ("face", "voice"):
        g = idx.assign(list_name=lists).groupby(f"{mod}_sha1")
        first = g.first()
        for sha, r in first.iterrows():
            ls = sorted(set(g.get_group(sha).list_name))
            rows.append({
                "uid": f"{mod}:{r[f'{mod}_path']}",
                "modality": mod,
                "loader": "file",
                "ref": str(root / r[f"{mod}_path"]),
                "sha1": sha,
                "external": False,
                "split": "train" if ls[0].startswith("train") else "dev",
                "lists": ",".join(ls),
                "identity": r.identity if isinstance(r.identity, str) else "",
                "gender": r.gender if isinstance(r.gender, str) else "",
            })
    return _frame(rows)


def train_shift() -> pd.DataFrame:
    c = challenge()
    v = c[(c.modality == "voice") & (c.split == "train")].copy()
    v["uid"] = v.uid + "#shift"
    v["loader"] = "file_shift"
    return _frame(v.to_dict("records"))


def _zip_members(zpath: Path, exts: tuple[str, ...]) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(zpath) as zf:
        return [i for i in zf.infolist() if not i.is_dir() and i.filename.lower().endswith(exts)]


def nym_aug_faces() -> pd.DataFrame:
    z = paths.raw() / "nym_aug" / "augmented_faces.zip"
    rows = []
    for i in _zip_members(z, (".jpg", ".jpeg", ".png")):
        p = PurePosixPath(i.filename)
        rows.append({"uid": i.filename, "modality": "face", "loader": "zip", "ref": i.filename,
                     "container": str(z), "external": False, "aug": _aug_kind(p), "identity": p.parts[-2],
                     "orig_path": f"faces/English/{p.parts[-2]}/{p.name}", "split": "train"})
    return _frame(rows)


def nym_aug_voices() -> pd.DataFrame:
    z = paths.raw() / "nym_aug" / "augmented_voices.zip"
    rows = []
    for i in _zip_members(z, (".wav", ".flac")):
        p = PurePosixPath(i.filename)
        rows.append({"uid": i.filename, "modality": "voice", "loader": "zip", "ref": i.filename,
                     "container": str(z), "external": False, "aug": _aug_kind(p), "identity": p.parts[-2],
                     "orig_path": f"voices/English/{p.parts[-2]}/{p.name}", "split": "train"})
    return _frame(rows)


def _aug_kind(p: PurePosixPath) -> str:
    known = ("flip", "blur", "bright", "speed_09", "speed_11", "noise_20db")
    for part in reversed(p.parts[:-1]):
        if part in known:
            return part
    for k in known:
        if k in p.name:
            return k
    return ""


def mavceleb(version: str) -> pd.DataFrame:
    """MAV-Celeb train zip: faces/<lang>/<id>/<video>/*.jpg and voices/<lang>/<id>/<video>/*.wav
    (nesting depth may vary; identity = the idNNNN path part)."""
    name = {"v1": "mavceleb_v1_train.zip", "v2": "mavceleb_v2_complete.zip", "v3": "mavceleb_v3_tran.zip"}[version]
    z = paths.raw() / "mavceleb" / name
    rows = []
    for i in _zip_members(z, (".jpg", ".jpeg", ".png", ".wav")):
        p = PurePosixPath(i.filename)
        mod = "voice" if p.suffix.lower() == ".wav" else "face"
        ident = next((x for x in p.parts if x.startswith("id") and x[2:].isdigit()), "")
        lang = next((x for x in p.parts if x.lower() in {"english", "urdu", "german", "hindi"}), "")
        if lang.lower() in {"bengali", "bangla"}:
            continue  # never Bengali speech or its paired faces
        rows.append({"uid": i.filename, "modality": mod, "loader": "zip", "ref": i.filename,
                     "container": str(z), "external": True, "identity": f"mav{version}_{ident}",
                     "lang_folder": lang, "video": p.parts[-2] if len(p.parts) > 2 else ""})
    return _frame(rows)


def vox2(zip_name: str, prefix: str) -> pd.DataFrame:
    z = paths.raw() / "vox2" / zip_name
    rows = []
    for i in _zip_members(z, (".mp4",)):
        parts = PurePosixPath(i.filename).parts  # .../idXXXXX/<video>/<clip>.mp4
        rows.append({"uid": i.filename, "modality": "av", "loader": "zip", "ref": i.filename,
                     "container": str(z), "external": True, "identity": f"{prefix}_{parts[-3]}",
                     "video": parts[-2], "clip": PurePosixPath(parts[-1]).stem})
    return _frame(rows)


LIST_REGISTRY = "list_sources.json"


def list_root(source: str) -> Path:
    import json

    reg = paths.data_root() / "work" / LIST_REGISTRY
    roots = json.loads(reg.read_text()) if reg.exists() else {}
    if source not in roots:
        raise ValueError(f"{source} is not registered in {reg} (python -m tv2.evallists register)")
    return Path(roots[source])


def list_files(root: Path) -> list[tuple[str, str, Path]]:
    """(track, list name, list file) of every FLAG-style list under root: <track>/<name>.txt."""
    return [(f.parent.name, f.stem, f) for f in sorted(root.glob("*/*.txt"))]


def lists(source: str) -> pd.DataFrame:
    """One row per unique file content named by the lists (lines '<pair_id> <voice> <face>', paths relative to the
    list's folder). No language ID and no drops: test inputs are only embedded."""
    import hashlib

    root = list_root(source)
    seen: dict[tuple[str, str], dict] = {}
    for track, name, f in list_files(root):
        for line in f.read_text().split("\n"):
            if not line.strip():
                continue
            _, voice, face = line.split()
            for mod, rel in (("voice", voice), ("face", face)):
                path = f.parent / rel
                sha = hashlib.sha1(path.read_bytes()).hexdigest()
                r = seen.setdefault((mod, sha), {"uid": f"{mod}:{path.relative_to(root)}", "modality": mod,
                                                 "loader": "file", "ref": str(path), "sha1": sha, "external": False,
                                                 "split": "test", "lists": set()})
                r["lists"].add(f"{track}/{name}")
    rows = [{**r, "lists": ",".join(sorted(r["lists"]))} for r in seen.values()]
    return _frame(rows)


def build(source: str) -> pd.DataFrame:
    if source.startswith("lists_"):
        return lists(source)
    if source == "challenge":
        return challenge()
    if source == "train_shift":
        return train_shift()
    if source == "nym_aug_faces":
        return nym_aug_faces()
    if source == "nym_aug_voices":
        return nym_aug_voices()
    if source in ("mavv1", "mavv2", "mavv3"):
        return mavceleb(source[-2:])
    if source == "vox2test":
        return vox2("vox2_test_mp4.zip", "vox2test")
    if source in ("vox1test", "voxblink2"):  # YouTube-fetched (tailor.youtube); grows as it downloads
        from tailor.youtube import manifest

        return _frame(manifest(source).to_dict("records"))
    if source.startswith("vox2dev_"):
        k = int(source.split("_")[1])
        return vox2(f"vox2_mp4_{k}.zip", "vox2dev")
    raise ValueError(source)


ALL_SOURCES = ["challenge", "train_shift", "nym_aug_faces", "nym_aug_voices", "mavv1", "mavv2", "mavv3",
               "vox2test", *[f"vox2dev_{k}" for k in range(1, 7)], "vox1test", "voxblink2"]
