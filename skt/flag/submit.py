"""Submission zip writer and validator. The ONLY place SCORE_SIGN is applied.

Inputs are SIMILARITY scores (higher = same person), one pd.Series per list indexed by pair_id.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from flag import config
from flag.config import LIST_KEYS, submission_filename

ListKey = tuple[str, str]


def configured_sign() -> int | None:
    """The submission sign from config, for read-only checks (flag.eval_phase check)."""
    return config.SCORE_SIGN


def list_order(index: pd.DataFrame, split: str = "dev") -> dict[ListKey, list[str]]:
    """pair_ids of each official list, in file order."""
    out = {}
    for track, lang in LIST_KEYS:
        g = index[(index.split == split) & (index.track == track) & (index.lang == lang)]
        if g.empty:
            raise ValueError(f"no rows for {split}/{track}/{lang} in index")
        out[(track, lang)] = g.sort_values("row_in_list").pair_id.tolist()
    return out


def _format_list(series: pd.Series, order: list[str], key: ListKey) -> str:
    if series.index.has_duplicates:
        raise ValueError(f"{key}: duplicate pair_ids in scores")
    missing = set(order) - set(series.index)
    extra = set(series.index) - set(order)
    if missing or extra:
        raise ValueError(f"{key}: {len(missing)} missing and {len(extra)} unknown pair_ids")
    values = series.reindex(order).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{key}: NaN or inf scores")
    return "".join(f"{pid} {v:.6f}\n" for pid, v in zip(order, values, strict=True))


def write_zip(
    scores: Mapping[ListKey, pd.Series],
    out_path: str | Path,
    order: Mapping[ListKey, list[str]],
    *,
    raw: bool = False,
    sign: int | None = None,
) -> Path:
    """Write a CodaBench zip.

    scores: similarity per list (higher = same). SCORE_SIGN (or `sign`) is applied here.
    raw=True writes the given numbers verbatim, ignoring SCORE_SIGN. It exists only for the day-1
    direction check (flag.baseline_fop); do not use it anywhere else.
    """
    if not raw:
        sign = config.SCORE_SIGN if sign is None else sign
        if sign not in (1, -1):
            raise RuntimeError(
                "SCORE_SIGN is not set. Run the day-1 direction check and set flag.config.SCORE_SIGN."
            )
    if set(scores) != set(LIST_KEYS):
        raise ValueError(f"expected lists {LIST_KEYS}, got {sorted(scores)}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for track, lang in LIST_KEYS:
            s = scores[(track, lang)].astype(np.float64)
            submitted = s if raw else s * sign
            text = _format_list(submitted, order[(track, lang)], (track, lang))
            zf.writestr(f"{track}/{submission_filename(lang)}", text)
    return out_path


def read_zip(path: str | Path) -> dict[ListKey, pd.Series]:
    """Submitted scores per list, exactly as written (no sign handling)."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for track, lang in LIST_KEYS:
            name = f"{track}/{submission_filename(lang)}"
            df = pd.read_csv(
                io.BytesIO(zf.read(name)),
                sep=" ",
                header=None,
                names=["pair_id", "score"],
                dtype={0: str},
            )
            out[(track, lang)] = df.set_index("pair_id").score
    return out


def read_similarities(path: str | Path, sign: int | None = None) -> dict[ListKey, pd.Series]:
    """Scores of a CodaBench zip converted back to SIMILARITIES (higher = same).

    Submitted = SCORE_SIGN * similarity, so similarity = SCORE_SIGN * submitted (sign is +-1).
    Works for any team member's zip written with the same convention (lower = same on CodaBench).
    """
    sign = config.SCORE_SIGN if sign is None else sign
    if sign not in (1, -1):
        raise RuntimeError("SCORE_SIGN is not set")
    return {k: s * sign for k, s in read_zip(path).items()}


def validate_zip(path: str | Path, order: Mapping[ListKey, list[str]]) -> list[str]:
    """Return a list of problems; empty means the zip is valid."""
    problems = []
    expected = {f"{t}/{submission_filename(lang)}" for t, lang in LIST_KEYS}
    with zipfile.ZipFile(path) as zf:
        names = {n for n in zf.namelist() if not n.endswith("/")}
        if names != expected:
            problems.append(f"archive members {sorted(names)} != {sorted(expected)}")
            return problems
        for track, lang in LIST_KEYS:
            lines = zf.read(f"{track}/{submission_filename(lang)}").decode().splitlines()
            ids, vals = [], []
            for i, ln in enumerate(lines):
                parts = ln.split(" ")
                if len(parts) != 2:
                    problems.append(f"{track}/{lang} line {i + 1}: {ln!r}")
                    continue
                ids.append(parts[0])
                vals.append(float(parts[1]))
            if ids != order[(track, lang)]:
                problems.append(f"{track}/{lang}: pair_ids differ from the list (order or content)")
            if not np.isfinite(vals).all():
                problems.append(f"{track}/{lang}: non-finite scores")
    return problems
