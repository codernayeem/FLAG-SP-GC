"""Bank cache housekeeping (2026-11-05: the cache reached 318 GB and filled the WSL host drive).

Bank files in tailor_v1/cache are pure caches: tv1.data.bank rebuilds any of them from tailor_data/features in a few
minutes when a training run needs it. Frozen systems never read them (scoring uses tailor_data/features).

  python -m tv1.cachetool list                       sizes, last use, and the frozen systems whose members use each
  python -m tv1.cachetool unused [--keep SYSTEM ...] the files no listed system (default: the newest frozen system)
                                                     uses, as a plain list (review it; delete with your own command)
This tool never deletes anything.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml

from tv1.data import CACHE, HOST_DRIVE, REPO

SYSTEMS = REPO / "tailor_data" / "systems"


def uses() -> dict[str, set[str]]:
    """bank file name -> frozen systems whose member configs train on it."""
    out: dict[str, set[str]] = {}
    for cfg in SYSTEMS.glob("*/members/*/config.yaml"):
        c = yaml.safe_load(cfg.read_text())
        system = cfg.parents[2].name
        for side in ("face", "voice"):
            if c.get(side):
                out.setdefault(f"{side}__{'+'.join(c[side])}.npy", set()).add(system)
    return out


def files() -> list[Path]:
    return sorted(p for p in CACHE.glob("*.npy") if p.name.split("__")[0] in ("face", "voice", "voicewin"))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("list")
    u = sp.add_parser("unused")
    u.add_argument("--keep", nargs="*")
    a = ap.parse_args()
    use = uses()
    if a.cmd == "list":
        tot = 0
        for p in files():
            st = p.stat()
            tot += st.st_size
            last = time.strftime("%Y-%m-%d", time.localtime(max(st.st_atime, st.st_mtime)))
            sy = sorted(use.get(p.name, ()))
            print(f"{st.st_size / 1e9:6.1f} GB  {last}  {p.name}  [{', '.join(sy[-3:]) + (' ...' if len(sy) > 3 else '') or 'no frozen system'}]")
        import shutil

        print(f"total {tot / 1e9:.1f} GB in {CACHE}; host drive {HOST_DRIVE} free "
              f"{shutil.disk_usage(HOST_DRIVE).free / 1e9:.1f} GB" if HOST_DRIVE.exists() else "")
        return
    keep = set(a.keep) if a.keep else {max(SYSTEMS.glob("p0*"), key=lambda p: p.stat().st_mtime).name}
    for p in files():
        if not use.get(p.name, set()) & keep:
            print(p)


if __name__ == "__main__":
    main()
