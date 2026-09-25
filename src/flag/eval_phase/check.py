"""Pre-upload risk checklist for one submission zip.

    python -m flag.eval_phase check subs/eval/E1.zip --lists <eval dir> [--faces-report faces.json]

Each item is PASS, WARN or FAIL; any FAIL means do not upload.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from flag import ledger
from flag.config import LIST_KEYS, submission_filename
from flag.submit import configured_sign, validate_zip

FALLBACK_WARN = 0.05
DIRECTION_TAG = "direction check"

ListKey = tuple[str, str]


@dataclass(frozen=True)
class Item:
    status: str  # PASS | WARN | FAIL
    name: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.status}] {self.name}: {self.detail}"


def inferred_sign(df: pd.DataFrame) -> int | None:
    """Sign implied by the day-1 direction check rows, or None if the evidence is incomplete.

    flag.baseline_fop writes `day1_baseline_asis.zip` (raw distances, i.e. negated similarity) and
    `day1_baseline_negated.zip` (negated distances, i.e. similarity). The lower dev EER wins.
    """
    rows = df[df.hypothesis.astype(str).str.lower().str.contains(DIRECTION_TAG)]
    rows = rows.dropna(subset=["dev_overall"])
    asis = rows[rows.zip_path.astype(str).str.contains("asis")]
    neg = rows[rows.zip_path.astype(str).str.contains("negated")]
    if asis.empty or neg.empty:
        return None
    return 1 if neg.dev_overall.min() < asis.dev_overall.min() else -1


def check_sign(ledger_path: Path) -> list[Item]:
    sign = configured_sign()
    if sign not in (1, -1):
        return [Item("FAIL", "score sign", "the submission sign is not set in flag.config")]
    df = ledger.load(ledger_path)
    evidence = df[df.hypothesis.astype(str).str.lower().str.contains(DIRECTION_TAG)]
    if evidence.dev_overall.dropna().empty:
        return [Item("FAIL", "score sign", "no direction-check ledger row with a dev result")]
    inferred = inferred_sign(df)
    if inferred is None:
        return [Item("WARN", "score sign", f"set to {sign:+d}; ledger evidence is incomplete")]
    if inferred != sign:
        return [Item("FAIL", "score sign", f"config {sign:+d} but ledger implies {inferred:+d}")]
    return [Item("PASS", "score sign", f"{sign:+d}, consistent with the direction check")]


def _parse_member(text: str) -> tuple[list[str], np.ndarray, int]:
    ids, vals, bad = [], [], 0
    for ln in text.splitlines():
        parts = ln.split(" ")
        if len(parts) != 2:
            bad += 1
            continue
        ids.append(parts[0])
        try:
            vals.append(float(parts[1]))
        except ValueError:
            vals.append(np.nan)
    return ids, np.array(vals, dtype=np.float64), bad


def check_contents(zip_path: Path, order: dict[ListKey, list[str]]) -> list[Item]:
    items = []
    expected = {f"{t}/{submission_filename(lang)}" for t, lang in LIST_KEYS}
    with zipfile.ZipFile(zip_path) as zf:
        names = {n for n in zf.namelist() if not n.endswith("/")}
        if names != expected:
            return [Item("FAIL", "zip layout", f"members {sorted(names)} != {sorted(expected)}")]
        items.append(Item("PASS", "zip layout", "4 members in no_gender/ and gender/"))
        for track, lang in LIST_KEYS:
            key, want = f"{track}/{lang}", order[(track, lang)]
            ids, vals, bad = _parse_member(zf.read(f"{track}/{submission_filename(lang)}").decode())
            problems = []
            if bad:
                problems.append(f"{bad} malformed lines")
            if len(ids) != len(want):
                problems.append(f"{len(ids)} lines vs {len(want)} in the list")
            missing, extra = set(want) - set(ids), set(ids) - set(want)
            if missing or extra or len(set(ids)) != len(ids):
                problems.append(
                    f"{len(missing)} missing, {len(extra)} unknown, duplicates={len(ids) - len(set(ids))}"
                )
            elif ids != want:
                problems.append("order differs from the list file")
            if not np.isfinite(vals).all():
                problems.append(f"{int((~np.isfinite(vals)).sum())} NaN/inf scores")
            if problems:
                items.append(Item("FAIL", key, "; ".join(problems)))
            else:
                items.append(Item("PASS", key, f"{len(ids)} pairs, complete, in order, finite"))
    extra_problems = validate_zip(zip_path, order)
    if extra_problems:
        items.append(Item("FAIL", "validate_zip", "; ".join(extra_problems)))
    return items


def check_faces(report_path: Path) -> list[Item]:
    rates = json.loads(Path(report_path).read_text()).get("fallback_rate", {})
    if not rates:
        return [Item("WARN", "face fallback", f"no fallback_rate in {report_path}")]
    items = []
    for name, rate in sorted(rates.items()):
        status = "WARN" if rate > FALLBACK_WARN else "PASS"
        items.append(Item(status, f"face fallback {name}", f"{100 * rate:.1f}%"))
    return items


def run_checks(
    zip_path: str | Path,
    order: dict[ListKey, list[str]],
    ledger_path: Path = ledger.LEDGER,
    faces_report: str | Path | None = None,
    check_sign_evidence: bool = True,
) -> list[Item]:
    items = check_sign(ledger_path) if check_sign_evidence else []
    items += check_contents(Path(zip_path), order)
    if faces_report:
        items += check_faces(Path(faces_report))
    return items


def failed(items: list[Item]) -> bool:
    return any(i.status == "FAIL" for i in items)
