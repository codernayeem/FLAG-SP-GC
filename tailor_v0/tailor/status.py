"""Progress summary built from the logs and part folders.

    python -m tailor.status                      # print
    python -m tailor.status --memory FILE        # rewrite the "Source status" block of a memory file
    python -m tailor.status --memory FILE --loop 600   # keep doing it (started by resume.sh)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from tailor import paths
from tailor.download import ITEMS
from tailor.run_all import NEEDS, ORDER


def _alive(pattern: str) -> bool:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def source_line(src: str) -> str:
    root = paths.features(src)
    rep = root / "extract_report.json"
    if rep.exists():
        r = json.loads(rep.read_text())
        if r.get("complete"):
            parts = [f"{k[:-6]} {r[k]:,}" for k in ("face_items", "voice_items") if k in r]
            return f"DONE {src}: {', '.join(parts)}, dropped {r.get('dropped', 0)}, errors {r.get('errors', 0)}, {r.get('hours', '?')} h"
    done = {}
    for which in ("voice", "vattr", "face", "fattr"):
        d = root / f"_parts_{which}"
        if d.exists():
            n = 0
            for p in d.iterdir():
                if (p / "DONE").exists():
                    n += len(pd.read_parquet(p / "uids.parquet"))
            done[which] = n
    man = root / "manifest.parquet"
    total = ""
    if man.exists():
        m = pd.read_parquet(man, columns=["modality"])
        total = f" of {len(m):,} items"
    ready = all((paths.raw() / f"{r}.ok").exists() for r in NEEDS[src])
    if done:
        return f"IN PROGRESS {src}: " + ", ".join(f"{k} {v:,}" for k, v in done.items()) + total
    return f"{'QUEUED (download ready)' if ready else 'WAITING FOR DOWNLOAD'} {src}"


def download_lines() -> list[str]:
    out = []
    for it in ITEMS:
        f = paths.raw() / it.group / it.name
        if (f.parent / (f.name + ".ok")).exists():
            continue
        size = f.stat().st_size / 1e9 if f.exists() else 0.0
        out.append(f"{it.name}: {size:.1f} GB so far" if size else f"{it.name}: not started")
    return out or ["all downloads complete"]


def summary() -> str:
    lines = [f"last update {time.strftime('%Y-%m-%d %H:%M')} (auto: python -m tailor.status)"]
    lines.append(f"processes: download {'running' if _alive('tailor.download') else 'NOT running'}, "
                 f"run_all {'running' if _alive('tailor.run_all') else 'NOT running'}")
    lines += [f"- {source_line(s)}" for s in ORDER]
    lines.append("- downloads pending: " + "; ".join(download_lines()))
    err = paths.logs() / "run_all.stdout"
    if err.exists():
        tail = err.read_text(errors="ignore").splitlines()[-40:]
        if any("Traceback" in t or "RuntimeError" in t for t in tail):
            lines.append("- ERROR in run_all.stdout (see tail); fix, then bash tailor_v0/resume.sh")
    return "\n".join(lines)


BLOCK = re.compile(r"(\*\*Source status[^\n]*\*\*[^\n]*\n)(.*?)(\n\*\*|\Z)", re.S)


def write_memory(path: Path) -> None:
    text = path.read_text()
    new = BLOCK.sub(lambda m: m.group(1) + summary() + "\n" + m.group(3), text, count=1)
    if new != text:
        path.write_text(new)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", type=Path)
    ap.add_argument("--loop", type=int, default=0, help="seconds between updates (0 = once)")
    a = ap.parse_args(argv)
    while True:
        if a.memory:
            write_memory(a.memory)
        else:
            print(summary())
        if not a.loop:
            return 0
        time.sleep(a.loop)


if __name__ == "__main__":
    sys.exit(main())
