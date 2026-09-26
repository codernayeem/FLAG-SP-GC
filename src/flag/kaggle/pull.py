"""Poll a kernel, download its outputs, unpack features, log GPU quota.

    python -m flag.kaggle.pull <kernel-slug> [--wait]
Outputs land in runs/kaggle_out/<slug>/; any `features/<encoder>/` inside is merged into ./features/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time

from flag.kaggle.common import GPU_LOG, REPO_ROOT, WEEKLY_WARN_HOURS, kaggle, now_utc, username

DONE = ("complete", "error", "cancel")


def status(ref: str) -> str:
    out = kaggle("kernels", "status", ref).lower()
    for s in ("complete", "error", "cancelacknowledged", "cancelrequested", "running", "queued"):
        if s in out:
            return s
    return out.strip()


def quota_used_hours() -> float | None:
    for line in kaggle("quota").splitlines():
        parts = line.split()
        if parts and parts[0] == "GPU":
            return float(parts[1].rstrip("h"))
    return None


def log_quota(ref: str, state: str) -> None:
    used = quota_used_hours()
    new = not GPU_LOG.exists()
    with open(GPU_LOG, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "kernel", "state", "gpu_hours_used_this_week"])
        w.writerow([now_utc(), ref, state, used])
    if used is not None and used > WEEKLY_WARN_HOURS:
        print(f"WARNING: {used:.1f} GPU-h used this week (warn level {WEEKLY_WARN_HOURS})")


def pull(name: str, wait: bool = False, poll_s: int = 60) -> str:
    ref = name if "/" in name else f"{username()}/{name}"
    state = status(ref)
    while wait and not state.startswith(DONE):
        time.sleep(poll_s)
        state = status(ref)
    print(f"{ref}: {state}")
    if not state.startswith(DONE):
        return state
    out = REPO_ROOT / "runs" / "kaggle_out" / ref.split("/")[1]
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", ref, "-p", str(out), "-o")
    feats = out / "features"
    if feats.exists():
        for enc in feats.iterdir():
            dst = REPO_ROOT / "features" / enc.name
            shutil.copytree(enc, dst, dirs_exist_ok=True)
            print(f"features/{enc.name} updated")
    for sub in ("runs", "docs/sweeps", "docs/ablations"):
        src = out / sub
        if src.exists():
            shutil.copytree(src, REPO_ROOT / sub, dirs_exist_ok=True)
            print(f"{sub} merged")
    from flag import results

    added = results.merge_file(out / "docs" / "RESULTS.md") + results.sync()
    if added:
        print(f"docs/RESULTS.md: {added} rows added")
    log_quota(ref, state)
    print(f"outputs: {out}")
    return state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.kaggle.pull")
    ap.add_argument("kernel")
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args(argv)
    state = pull(a.kernel, a.wait)
    return 0 if state.startswith("complete") else 1


if __name__ == "__main__":
    sys.exit(main())
