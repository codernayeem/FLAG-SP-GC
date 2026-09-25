"""CLI for flag.eval_phase; see the package docstring."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flag import ledger
from flag.config import REPO_ROOT, get_paths
from flag.eval_phase import check, lists, manifest, pipeline
from flag.submit import list_order

SUBCOMMANDS = ("freeze", "dry-run", "check")


def _submit(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="flag.eval_phase")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--pipeline", default=str(manifest.DEFAULT_MANIFEST))
    ap.add_argument("--name", default="E1", help="pre-registered entry id, see docs/eval_plan.md")
    ap.add_argument("--hypothesis", default=None)
    ap.add_argument("--out", default=None, help="default: subs/eval/")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--faces-report", default=None)
    ap.add_argument("--dry-run", action="store_true", help="everything except the ledger entry")
    a = ap.parse_args(argv)
    res = pipeline.run_eval(
        a.eval_dir,
        a.pipeline,
        out_dir=a.out,
        name=a.name,
        hypothesis=a.hypothesis,
        dry_run=a.dry_run,
        data_root=a.data_root,
        faces_report=a.faces_report,
    )
    print(f"zip: {res.zip_path}" + (f"  ledger: {res.sub_id}" if res.sub_id else ""))
    return 0


def _freeze(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="flag.eval_phase freeze")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--index", default=None, help="default: $FLAG_WORK/index.parquet")
    ap.add_argument("--out", default=str(manifest.DEFAULT_MANIFEST))
    ap.add_argument("--backend", default="precomputed_scores", choices=list(manifest.BACKENDS))
    a = ap.parse_args(argv)
    index = a.index or get_paths().work / "index.parquet"
    m = manifest.freeze(a.runs, index, a.out, a.backend)
    n = sum(len(r["files"]) for r in m["runs"])
    print(f"wrote {a.out}: {len(m['runs'])} runs, {n} pinned files, git {m['git_sha']}")
    if m["git_dirty"]:
        print("WARNING: tracked files have uncommitted changes; commit before tagging")
    print("commit the manifest, then tag the freeze:")
    print(f"  git tag eval-freeze {m['git_sha']}")
    return 0


def _dry_run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="flag.eval_phase dry-run")
    ap.add_argument("--dev-root", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--work", default=str(REPO_ROOT / "subs" / "eval_dry_run"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    pipeline.dry_run(a.dev_root, a.run, a.work, a.seed)
    return 0


def _check(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="flag.eval_phase check")
    ap.add_argument("zip")
    ap.add_argument("--lists", required=True, help="root of the lists the zip answers")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--faces-report", default=None)
    ap.add_argument("--ledger", default=str(ledger.LEDGER))
    a = ap.parse_args(argv)
    index = lists.index_lists(a.lists, split=a.split)
    items = check.run_checks(a.zip, list_order(index, a.split), Path(a.ledger), a.faces_report)
    for it in items:
        print(it)
    bad = check.failed(items)
    print("DO NOT UPLOAD" if bad else "checklist passed")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        cmd = {"freeze": _freeze, "dry-run": _dry_run, "check": _check}[argv[0]]
        return cmd(argv[1:])
    return _submit(argv)


if __name__ == "__main__":
    sys.exit(main())
