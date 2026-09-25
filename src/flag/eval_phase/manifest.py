"""Frozen pipeline manifest and scoring backends.

The manifest (`frozen_manifest.json`) pins everything the eval submission depends on: run dirs with
the sha1 of every file in them, the index used to map dev pair ids to file contents, the encoders
whose caches must cover the eval files, the scoring backend, and the git sha. Every hash is
re-checked before a single score is computed.

A backend is a callable `score_lists(lists) -> {(track, lang): pd.Series}`; `lists` maps each list
key to its index rows (pair_id, face_sha1, voice_sha1, ...) and the returned Series hold
SIMILARITIES indexed by pair_id. Backends never apply a sign.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flag.config import LIST_KEYS, REPO_ROOT
from flag.data.index import sha1_file
from flag.ledger import git_sha

ListKey = tuple[str, str]
Lists = Mapping[ListKey, pd.DataFrame]
ScoreLists = Callable[[Lists], dict[ListKey, pd.Series]]

MANIFEST_VERSION = 1
DEFAULT_MANIFEST = REPO_ROOT / "frozen_manifest.json"
SCORE_FILES = ("eval_scores.parquet", "dev_scores.parquet")
CONTENT_KEY = ["track", "lang", "face_sha1", "voice_sha1"]


class ManifestError(RuntimeError):
    """The manifest is malformed or a pinned file changed since the freeze."""


def _store(p: Path) -> str:
    p = p.resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _resolve(s: str) -> Path:
    p = Path(s)
    return p if p.is_absolute() else REPO_ROOT / p


def _git_dirty() -> bool | None:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out.strip())


def _run_encoders(run_dir: Path) -> dict[str, list[str]]:
    cfg_path = run_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg = cfg or {}
    return {
        "face": list(cfg.get("face_encoders", [])),
        "voice": list(cfg.get("voice_encoders", [])),
    }


def freeze(
    run_dirs: list[str | Path],
    index_path: str | Path,
    out: str | Path = DEFAULT_MANIFEST,
    backend: str = "precomputed_scores",
) -> dict:
    """Write the manifest; returns it. Fails if a run has no score file for the backend."""
    runs, face_enc, voice_enc = [], [], []
    for d in map(Path, run_dirs):
        if not d.is_dir():
            raise ManifestError(f"run dir not found: {d}")
        files = {
            p.relative_to(d).as_posix(): sha1_file(p) for p in sorted(d.rglob("*")) if p.is_file()
        }
        if backend == "precomputed_scores" and not any(f in files for f in SCORE_FILES):
            raise ManifestError(f"{d}: none of {SCORE_FILES}")
        runs.append({"dir": _store(d), "files": files})
        enc = _run_encoders(d)
        face_enc += [e for e in enc["face"] if e not in face_enc]
        voice_enc += [e for e in enc["voice"] if e not in voice_enc]
    index_path = Path(index_path)
    if not index_path.is_file():
        raise ManifestError(f"index not found: {index_path}")
    manifest = {
        "version": MANIFEST_VERSION,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha(),
        "git_dirty": _git_dirty(),
        "backend": backend,
        "combine": "mean",
        "index": {"path": _store(index_path), "sha1": sha1_file(index_path)},
        "encoders": {"face": face_enc, "voice": voice_enc},
        "runs": runs,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    return manifest


def load(path: str | Path) -> dict:
    """Read the manifest and verify every pinned hash; raises ManifestError on any mismatch."""
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    m = json.loads(path.read_text())
    for key in ("version", "backend", "index", "runs", "encoders"):
        if key not in m:
            raise ManifestError(f"manifest lacks {key!r}")
    if m["version"] != MANIFEST_VERSION:
        raise ManifestError(f"manifest version {m['version']} != {MANIFEST_VERSION}")
    if not m["runs"]:
        raise ManifestError("manifest lists no runs")
    pinned = [(_resolve(m["index"]["path"]), m["index"]["sha1"])]
    for run in m["runs"]:
        d = _resolve(run["dir"])
        pinned += [(d / rel, digest) for rel, digest in run["files"].items()]
    bad = [str(p) for p, digest in pinned if not p.is_file() or sha1_file(p) != digest]
    if bad:
        raise ManifestError(f"{len(bad)} pinned files missing or changed, e.g. {bad[:3]}")
    return m


def manifest_sha1(path: str | Path) -> str:
    return sha1_file(Path(path))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def _content_table(scores: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Score table keyed by (track, lang, face_sha1, voice_sha1)."""
    if {"face_sha1", "voice_sha1"} <= set(scores.columns):
        table = scores[CONTENT_KEY + ["similarity"]]
    else:
        ref = index[index.split == "dev"][["track", "lang", "pair_id", "face_sha1", "voice_sha1"]]
        table = scores.merge(ref, on=["track", "lang", "pair_id"], how="left", validate="1:1")
        if table.face_sha1.isna().any():
            raise ManifestError("score rows whose pair_id is not in the pinned index")
    spread = table.groupby(CONTENT_KEY).similarity.agg(["min", "max"])
    if (spread["min"] != spread["max"]).any():
        raise ManifestError("same (face, voice) content scored differently within a list")
    return table.drop_duplicates(CONTENT_KEY).set_index(CONTENT_KEY).similarity


class PrecomputedScores:
    """Looks up precomputed similarities by file content; the mean over runs is the score.

    Works for any list whose (face, voice) pairs were scored in advance, which makes the dev dry
    run possible before the model backends exist. It cannot score unseen eval content: that raises.
    """

    def __init__(self, tables: list[pd.Series]):
        self.tables = tables

    @classmethod
    def from_manifest(cls, m: dict) -> PrecomputedScores:
        index = pd.read_parquet(_resolve(m["index"]["path"]))
        tables = []
        for run in m["runs"]:
            d = _resolve(run["dir"])
            name = next(f for f in SCORE_FILES if f in run["files"])
            tables.append(_content_table(pd.read_parquet(d / name), index))
        return cls(tables)

    def __call__(self, lists: Lists) -> dict[ListKey, pd.Series]:
        out = {}
        for track, lang in LIST_KEYS:
            rows = lists[(track, lang)]
            keys = pd.MultiIndex.from_arrays(
                [[track] * len(rows), [lang] * len(rows), rows.face_sha1, rows.voice_sha1],
                names=CONTENT_KEY,
            )
            per_run = []
            for t in self.tables:
                vals = t.reindex(keys).to_numpy(dtype=np.float64)
                if np.isnan(vals).any():
                    raise KeyError(
                        f"{track}/{lang}: {int(np.isnan(vals).sum())} pairs have no precomputed "
                        "score; this backend only replays scored content"
                    )
                per_run.append(vals)
            sims = per_run[0] if len(per_run) == 1 else np.mean(per_run, axis=0)
            out[(track, lang)] = pd.Series(sims, index=rows.pair_id.to_numpy(), name="similarity")
        return out


BACKENDS: dict[str, Callable[[dict], ScoreLists]] = {
    "precomputed_scores": PrecomputedScores.from_manifest,
}


def load_backend(m: dict) -> ScoreLists:
    if m["backend"] not in BACKENDS:
        raise ManifestError(f"unknown backend {m['backend']!r}; known: {sorted(BACKENDS)}")
    if m.get("combine", "mean") != "mean":
        raise ManifestError(f"unsupported combine rule {m['combine']!r}")
    return BACKENDS[m["backend"]](m)


def local_eers(m: dict) -> list[float] | None:
    """Local CV EERs (list order) of a single-run manifest, if all four are known."""
    if len(m["runs"]) != 1:
        return None
    p = _resolve(m["runs"][0]["dir"]) / "summary.json"
    if not p.exists():
        return None
    local = json.loads(p.read_text()).get("local", {})
    vals = [local.get(c) for c in ("Std-En", "Std-Un", "Gen-En", "Gen-Un")]
    return None if any(v is None for v in vals) else [float(v) for v in vals]
