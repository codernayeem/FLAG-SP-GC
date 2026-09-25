"""Local CV of the FOP baseline plus a structure comparison with the dev lists.

python -m flag.validation [--epochs 82] [--jobs 5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

from flag.config import REPO_ROOT, get_paths
from flag.validation.evaluate import evaluate, summary_line
from flag.validation.lists import official_lists
from flag.validation.pairs import list_structure, save_folds
from flag.validation.systems import FopSystem, provided_features

DEV_BASELINE = {"Std-En": 32.54, "Std-Un": 38.12, "Gen-En": 32.99, "Gen-Un": 44.01}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=82)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    paths = get_paths()
    rows, _ = provided_features()
    train = rows[rows.split == "train"]
    folds = save_folds(paths.work / "folds.json", train)[str(args.seed)]
    print("folds (held-out identities per fold):", [len(f) for f in folds])

    dev = official_lists(rows)
    from flag.validation.evaluate import fold_lists

    held = train[train.identity.isin(folds[0])]
    synth = fold_lists(held, 0, args.seed)
    struct = [{"list": f"dev/{t}/{lang}", **list_structure(p)} for (t, lang), p in dev.items()]
    struct += [{"list": f"local/{n}", **list_structure(tl.pairs)} for n, tl in synth.items()]
    print(pd.DataFrame(struct).round(3).to_string(index=False))

    t0 = time.time()
    df = evaluate(FopSystem(epochs=args.epochs), rows, folds, seed=args.seed, n_jobs=args.jobs)
    print(df.round(2).to_string(index=False))
    print("local :", summary_line(df))
    print("dev   :", " | ".join(f"{k} {v:.2f}" for k, v in DEV_BASELINE.items()))
    print(f"runtime {time.time() - t0:.0f} s")
    out = REPO_ROOT / "runs" / "p01_fop_localcv.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"epochs": args.epochs, "table": df.to_dict("records")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
