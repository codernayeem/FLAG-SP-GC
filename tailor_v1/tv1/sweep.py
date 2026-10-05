"""Run many variants of a base config in parallel subprocesses.

python -m tv1.sweep tailor_v1/sweeps/x.yaml [--jobs 3]
sweep yaml: {base: path, jobs: 3, runs: [{name: ..., set: [k=v, ...]}, ...]}
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from tv1.run import ROOT


def one(base: str, run: dict, log_dir: Path) -> str:
    cmd = [sys.executable, "-m", "tv1.run", base, "--name", run["name"], "--set", *run.get("set", [])]
    log = log_dir / f"{run['name']}.log"
    with log.open("w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    lines = [ln for ln in log.read_text().splitlines() if ln.startswith(f"[{run['name']}] ")][-2:]
    return f"rc={rc} " + " | ".join(lines) if lines else f"rc={rc} FAILED, see {log}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--jobs", type=int)
    a = ap.parse_args()
    sw = yaml.safe_load(Path(a.sweep).read_text())
    log_dir = ROOT / "runs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs or sw.get("jobs", 3)) as ex:
        for out in ex.map(lambda r: one(sw["base"], r, log_dir), sw["runs"]):
            print(out, flush=True)


if __name__ == "__main__":
    main()
