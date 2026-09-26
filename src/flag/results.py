"""Master results table: docs/RESULTS.md, one row per training or evaluation run.

Columns: time (UTC), name, method, result, comment. Rows carry a hidden key (the run id or a
manual name) so the same run is never added twice.

    python -m flag.results add --name NAME --method "..." --result "..." [--comment "..."]
    python -m flag.results sync          # add rows for runs/*/summary.json not yet in the table
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from flag.config import docs_dir, runs_dir

HEADER = """# Master results

Every training and evaluation run, newest last. EER in percent, lower is better.
Local CV = protocol v2 unless noted: 5 identity-disjoint folds (unseen speakers), pooled with
identity-bootstrap 95% CI. Std/Gen-En = unseen + heard; Std/Gen-Shift = unseen + degraded audio
(proxy for unheard, not a language change); Std-Seen = seen speakers, held-out segments;
`overall` = official-like mean (heard pair + unheard stand-in when available).
Dev = CodaBench numbers from the ledger (true unseen + unheard).

| time (UTC) | name | method | result | comment |
|---|---|---|---|---|
"""
KEY_RE = re.compile(r"<!--key:(.*?)-->")


def path() -> Path:
    return docs_dir() / "RESULTS.md"


def _clean(s: str) -> str:
    return str(s).replace("|", "/").replace("\n", " ").strip()


def keys() -> set[str]:
    p = path()
    return set(KEY_RE.findall(p.read_text(encoding="utf-8"))) if p.exists() else set()


def append(
    name: str, method: str, result: str, comment: str = "", key: str = "", time: str = ""
) -> bool:
    """Add one row; returns False if a row with the same key exists."""
    key = key or name
    if key in keys():
        return False
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(HEADER, encoding="utf-8")
    time = time or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    row = f"| {time} | {_clean(name)} | {_clean(method)} | {_clean(result)} | {_clean(comment)} <!--key:{key}--> |\n"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(row)
    return True


def _fmt_local(summary: dict) -> str:
    loc = summary.get("local", {})
    parts = [f"{c} {v:.2f}" for c, v in loc.items() if v is not None]
    if "local_overall" in summary:
        parts.append(f"overall {summary['local_overall']:.2f}")
    return "local CV: " + ", ".join(parts) if parts else "no local result"


def _method_from_config(cfg_path: Path) -> tuple[str, str]:
    import yaml

    text = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
    comment = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), "")
    raw = yaml.safe_load(text) or {}
    scoring = (raw.pop("run", None) or {}).get("scoring")
    keys_ = [
        "face_encoders",
        "voice_encoders",
        "arch",
        "p_in",
        "cls_loss",
        "w_mse",
        "w_nce",
        "batch_gender_mode",
        "epochs",
    ]
    method = "head " + ", ".join(f"{k}={raw[k]}" for k in keys_ if k in raw)
    if scoring:
        method += "; scoring: " + " > ".join(map(str, scoring))
    return method, comment


def row_for_run(run_dir: Path) -> dict | None:
    s = run_dir / "summary.json"
    if not s.exists():
        return None
    summary = json.loads(s.read_text())
    method, comment = _method_from_config(run_dir / "config.yaml")
    stamp = run_dir.name.split("_")[0]
    try:
        time = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        time = ""
    note = f"protocol {summary.get('protocol', 'v1')}; run {run_dir.name}"
    if comment:
        note = f"{comment}; {note}"
    return {
        "name": Path(summary.get("config", run_dir.name)).stem,
        "method": method,
        "result": _fmt_local(summary),
        "comment": note,
        "key": run_dir.name,
        "time": time,
    }


def sync() -> int:
    added = 0
    for d in sorted(runs_dir().glob("2*_*")):
        row = row_for_run(d)
        if row and append(**row):
            added += 1
    return added


def merge_file(other: Path) -> int:
    """Append rows of another RESULTS.md (e.g. from a Kaggle job) whose keys are not present."""
    if not other.exists():
        return 0
    have, added = keys(), 0
    for line in other.read_text(encoding="utf-8").splitlines():
        m = KEY_RE.search(line)
        if m and m.group(1) not in have and line.startswith("| "):
            p = path()
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(HEADER, encoding="utf-8")
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            have.add(m.group(1))
            added += 1
    return added


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.results")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    for f in ("name", "method", "result"):
        a.add_argument(f"--{f}", required=True)
    a.add_argument("--comment", default="")
    a.add_argument("--key", default="")
    a.add_argument("--time", default="")
    sub.add_parser("sync")
    args = ap.parse_args(argv)
    if args.cmd == "add":
        ok = append(args.name, args.method, args.result, args.comment, args.key, args.time)
        print("added" if ok else "already present")
    else:
        print(f"{sync()} rows added")
    return 0


if __name__ == "__main__":
    sys.exit(main())
