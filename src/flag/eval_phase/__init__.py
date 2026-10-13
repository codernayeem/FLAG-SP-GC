"""Eval-phase lockdown (P10).

    python -m flag.eval_phase --eval-dir <dir> --pipeline frozen_manifest.json [--dry-run]
    python -m flag.eval_phase freeze --runs <run_dir> [<run_dir> ...]
    python -m flag.eval_phase dry-run --dev-root <dev dir> --run <run_dir>
    python -m flag.eval_phase check <zip> --lists <dir> [--faces-report faces.json]

Rules: 15 eval submissions in total, nothing is tuned on eval, the plan in docs/eval_plan.md is
fixed before the lists arrive. Scores stay similarities; only flag.submit.write_zip applies the
sign. The human uploads; this code never reports leaderboard numbers.
"""
