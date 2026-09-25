"""Submission ledger, budget guard and daily planning (P09).

The human uploads to CodaBench; this file records what was uploaded and what came back.
EER columns are in percent, list order = config.LIST_KEYS:
    no_gender/English, no_gender/Bangla, gender/English, gender/Bangla

    python -m flag.ledger add subs/x.zip --hypothesis "..." [--run RUN_ID] [--phase progress]
    python -m flag.ledger result <sub_id> <ng_en> <ng_bn> <g_en> <g_bn>
    python -m flag.ledger report       # dev-vs-local deltas and Spearman(local, dev)
    python -m flag.ledger plan-day     # today's queue from docs/pending_ablations.yaml

Submission policy (the code warns where it can check it):
1. One change per submission while ablating. `add` warns when a hypothesis reads like several.
2. A change is confirmed only if it improves both local CV and dev over the best earlier
   submission that has both numbers. `result` prints the verdict.
3. Never submit un-evaluated configs: every progress submission carries local CV numbers.
   `add` warns without them and `plan-day` drops such entries.
4. Keep >= 20 progress submissions unused until 2026-11-05 UTC. `add` warns and `plan-day` caps.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from flag.config import LIST_KEYS, REPO_ROOT
from flag.submit import read_zip

LEDGER = REPO_ROOT / "ledger.csv"
PENDING = REPO_ROOT / "docs" / "pending_ablations.yaml"
RESERVE_UNTIL = datetime(2026, 11, 5, tzinfo=timezone.utc)
RESERVE_SLOTS = 20
PENDING_FIELDS = ("name", "zip", "hypothesis", "expected_gain", "uncertainty", "local_overall")
LIMITS = {"progress": {"day": 15, "total": 150}, "eval": {"day": 15, "total": 15}}
NEAR_DUPLICATE_RHO = 0.995
LIST_TAGS = [f"{t}_{lang}" for t, lang in LIST_KEYS]
COLUMNS = (
    [
        "sub_id",
        "created_utc",
        "phase",
        "zip_path",
        "zip_sha1",
        "run_ids",
        "config_hash",
        "git_sha",
        "hypothesis",
    ]
    + [f"local_{t}" for t in LIST_TAGS]
    + ["local_overall"]
    + [f"dev_{t}" for t in LIST_TAGS]
    + ["dev_overall"]
)


def load(path: Path = LEDGER) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"sub_id": str, "zip_sha1": str, "git_sha": str})


def save(df: pd.DataFrame, path: Path = LEDGER) -> None:
    df[COLUMNS].to_csv(path, index=False)


def git_sha() -> str:
    """Short commit sha; on Kaggle (no git checkout) read the one stamped into the code dataset."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        stamp = Path(__file__).with_name("_build_sha.txt")
        return stamp.read_text().strip() if stamp.exists() else "unknown"


def sha1(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def budget_left(df: pd.DataFrame, phase: str, now: datetime) -> tuple[int, int]:
    """(left today UTC, left in total) for a phase."""
    d = df[df.phase == phase]
    today = now.strftime("%Y-%m-%d")
    used_today = int(d.created_utc.astype(str).str.startswith(today).sum())
    return LIMITS[phase]["day"] - used_today, LIMITS[phase]["total"] - len(d)


def near_duplicates(df: pd.DataFrame, zip_path: Path) -> list[tuple[str, float]]:
    """Previous submissions whose per-list Spearman rho with this zip exceeds the threshold on every list."""
    new = read_zip(zip_path)
    hits = []
    for _, row in df.iterrows():
        p = Path(row.zip_path)
        p = p if p.is_absolute() else REPO_ROOT / p
        if not p.exists():
            continue
        old = read_zip(p)
        rhos = [
            spearmanr(new[k].to_numpy(), old[k].reindex(new[k].index).to_numpy())[0]
            for k in LIST_KEYS
        ]
        if min(rhos) > NEAR_DUPLICATE_RHO:
            hits.append((row.sub_id, float(min(rhos))))
    return hits


def add(
    zip_path: str,
    hypothesis: str,
    run_ids: str = "",
    config_hash: str = "",
    phase: str = "progress",
    local: list[float] | None = None,
    force: bool = False,
    now: datetime | None = None,
    path: Path = LEDGER,
) -> str:
    now = now or datetime.now(timezone.utc)
    df = load(path)
    day_left, total_left = budget_left(df, phase, now)
    if (day_left <= 0 or total_left <= 0) and not force:
        raise RuntimeError(
            f"{phase} budget exhausted: {day_left} left today, {total_left} left in total"
        )
    zp = Path(zip_path).resolve()
    digest = sha1(zp)
    if digest in set(df.zip_sha1.astype(str)):
        raise RuntimeError("this exact zip is already in the ledger")
    for sub_id, rho in near_duplicates(df, zp):
        print(
            f"WARNING: near-duplicate of {sub_id} (min per-list Spearman {rho:.4f}); likely a wasted slot"
        )
    if phase == "progress" and now < RESERVE_UNTIL and total_left - 1 < RESERVE_SLOTS:
        print(f"WARNING: fewer than {RESERVE_SLOTS} progress submissions would remain before 5 Nov")
    if phase == "progress" and not local:
        print("WARNING: no local CV numbers; policy says never submit un-evaluated configs")
    if phase == "progress" and looks_multi_change(hypothesis):
        print("WARNING: hypothesis reads like several changes; policy is one change per submission")

    sub_id = f"{phase[0]}{len(df[df.phase == phase]) + 1:03d}"
    try:
        rel = zp.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = str(zp)
    rec = {c: np.nan for c in COLUMNS}
    rec.update(
        sub_id=sub_id,
        created_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        phase=phase,
        zip_path=rel,
        zip_sha1=digest,
        run_ids=run_ids,
        config_hash=config_hash,
        git_sha=git_sha(),
        hypothesis=hypothesis,
    )
    if local:
        rec.update({f"local_{t}": v for t, v in zip(LIST_TAGS, local, strict=True)})
        rec["local_overall"] = float(np.mean(local))
    df = pd.concat([df, pd.DataFrame([rec])], ignore_index=True)
    save(df, path)
    print(f"added {sub_id}: {rel}  ({day_left - 1} left today, {total_left - 1} left in {phase})")
    return sub_id


def result(sub_id: str, eers: list[float], path: Path = LEDGER) -> None:
    df = load(path)
    hit = df.sub_id == sub_id
    if not hit.any():
        raise KeyError(f"unknown submission {sub_id}")
    for t, v in zip(LIST_TAGS, eers, strict=True):
        df.loc[hit, f"dev_{t}"] = v
    df.loc[hit, "dev_overall"] = float(np.mean(eers))
    save(df, path)
    print(f"{sub_id}: dev overall {np.mean(eers):.2f}")
    print(verdict(df, sub_id))


def looks_multi_change(hypothesis: str) -> bool:
    h = f" {hypothesis.lower()} "
    return any(sep in h for sep in (";", " + ", " and also ", " plus "))


def verdict(df: pd.DataFrame, sub_id: str) -> str:
    """CONFIRMED only if local and dev overall both beat the best earlier submission with both."""
    pos = df.index[df.sub_id == sub_id][0]
    row = df.loc[pos]
    earlier = df.loc[: pos - 1].dropna(subset=["local_overall", "dev_overall"])
    earlier = earlier[earlier.phase == row.phase]
    if pd.isna(row.local_overall):
        return f"{sub_id}: NOT CONFIRMED (no local CV numbers)"
    if earlier.empty:
        return f"{sub_id}: reference point (no earlier submission with both numbers)"
    best_local, best_dev = earlier.local_overall.min(), earlier.dev_overall.min()
    ok = row.local_overall < best_local and row.dev_overall < best_dev
    word = "CONFIRMED" if ok else "NOT CONFIRMED"
    return (
        f"{sub_id}: {word} (local {row.local_overall:.2f} vs best {best_local:.2f}, "
        f"dev {row.dev_overall:.2f} vs best {best_dev:.2f})"
    )


def report(path: Path = LEDGER) -> pd.DataFrame:
    """One row per submission with dev minus local EER per condition (positive = dev worse)."""
    df = load(path)
    cols = ["sub_id", "created_utc", "phase", "hypothesis", "local_overall", "dev_overall"]
    view = df[cols].copy()
    for tag in [*LIST_TAGS, "overall"]:
        dev = pd.to_numeric(df[f"dev_{tag}"], errors="coerce")
        local = pd.to_numeric(df[f"local_{tag}"], errors="coerce")
        view[f"delta_{tag}"] = dev - local
    view["best_so_far"] = pd.to_numeric(view.dev_overall, errors="coerce").cummin()
    return view


def correlation(path: Path = LEDGER) -> str:
    """Spearman(local overall, dev overall) via flag.validation.calibration."""
    from flag.validation.calibration import MIN_RESULTS, local_vs_dev

    n, rho = local_vs_dev(path)
    if rho is None:
        return f"Spearman(local, dev overall): {n} submissions with both, need {MIN_RESULTS}"
    return f"Spearman(local, dev overall) over {n} submissions: {rho:.3f}"


def load_pending(path: Path = PENDING) -> pd.DataFrame:
    """Validated pending ablations; raises ValueError on schema errors."""
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected a list of entries")
    for i, it in enumerate(items):
        missing = [f for f in PENDING_FIELDS if not isinstance(it, dict) or f not in it]
        if missing:
            raise ValueError(f"{path} entry {i}: missing {missing}")
        if not float(it["uncertainty"]) > 0:
            raise ValueError(f"{path} entry {i}: uncertainty must be > 0")
    df = pd.DataFrame(items, columns=list(PENDING_FIELDS))
    if df.name.duplicated().any():
        raise ValueError(f"{path}: duplicate names")
    return df


def plan_day(
    pending: Path = PENDING, path: Path = LEDGER, now: datetime | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Today's progress queue ordered by expected_gain / uncertainty, capped by the budget."""
    now = now or datetime.now(timezone.utc)
    df, items = load(path), load_pending(pending)
    reserve = RESERVE_SLOTS if now < RESERVE_UNTIL else 0
    day_left, total_left = budget_left(df, "progress", now)
    cap = max(0, min(day_left, total_left - reserve))
    notes = [
        f"budget: {day_left} left today, {total_left} left in total, {reserve} reserved "
        f"-> {cap} slots today"
    ]
    done = set(df.zip_sha1.astype(str))
    keep = []
    for _, it in items.iterrows():
        z = Path(it.zip) if Path(it.zip).is_absolute() else REPO_ROOT / it.zip
        if pd.isna(it.local_overall):
            notes.append(f"skip {it['name']}: no local CV (never submit un-evaluated configs)")
        elif z.exists() and sha1(z) in done:
            notes.append(f"skip {it['name']}: zip already in the ledger")
        else:
            if not z.exists():
                notes.append(f"note {it['name']}: zip not built yet ({it.zip})")
            keep.append(it)
    queue = pd.DataFrame(keep, columns=items.columns)
    queue["priority"] = queue.expected_gain.astype(float) / queue.uncertainty.astype(float)
    queue = queue.sort_values("priority", ascending=False, kind="stable")
    if len(queue) > cap:
        notes.append(f"deferred: {', '.join(queue.name.iloc[cap:])}")
    return queue.head(cap).reset_index(drop=True), notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="flag.ledger")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("zip")
    a.add_argument("--hypothesis", required=True)
    a.add_argument("--run", default="")
    a.add_argument("--config-hash", default="")
    a.add_argument("--phase", choices=list(LIMITS), default="progress")
    a.add_argument("--local", nargs=4, type=float, metavar=("NG_EN", "NG_BN", "G_EN", "G_BN"))
    a.add_argument("--force", action="store_true", help="override the budget guard")
    r = sub.add_parser("result")
    r.add_argument("sub_id")
    r.add_argument("eers", nargs=4, type=float, metavar=("NG_EN", "NG_BN", "G_EN", "G_BN"))
    sub.add_parser("report")
    plan = sub.add_parser("plan-day")
    plan.add_argument("--pending", default=str(PENDING))
    args = ap.parse_args(argv)

    if args.cmd == "add":
        add(
            args.zip,
            args.hypothesis,
            args.run,
            args.config_hash,
            args.phase,
            args.local,
            args.force,
        )
    elif args.cmd == "result":
        result(args.sub_id, args.eers)
    elif args.cmd == "plan-day":
        queue, notes = plan_day(Path(args.pending))
        for n in notes:
            print(n)
        cols = ["name", "priority", "expected_gain", "uncertainty", "local_overall", "zip"]
        print(queue[cols].to_string(index=False) if len(queue) else "nothing to submit today")
    else:
        with pd.option_context("display.width", 250, "display.max_colwidth", 50):
            print(report().to_string(index=False))
        print(correlation())
    return 0


if __name__ == "__main__":
    sys.exit(main())
