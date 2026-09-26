"""Kaggle job: head training / sweeps on cached features (the local laptop has too little RAM).

    python -m flag.kaggle.push head-<name> --module flag.jobs.run_head \
        --datasets flag27-feat-arcface-r50,flag27-feat-ecapa-provided -- \
        --configs configs/head_arcface_ecapa.yaml [--sweep configs/sweep.yaml --random 16] [--jobs 4]

Every attached flag27-feat-* dataset is linked into $FLAG_OUT/features/<encoder> (name read from
its meta.json). The index and folds are rebuilt from the data dataset with the same code and seeds
as locally. Results land in $FLAG_OUT/runs/ and are merged locally by flag.kaggle.pull.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from flag.config import get_paths
from flag.data.index import build_index, files_table


def link_features(out: Path) -> list[str]:
    root = Path("/kaggle/tmp/features")  # outside /kaggle/working: links are not exported
    root.mkdir(parents=True, exist_ok=True)
    found = []
    for meta in Path("/kaggle/input").rglob("meta.json"):
        d = meta.parent
        if not (d / "emb.npy").exists() and not (d / "index_external.parquet").exists():
            continue
        enc = json.loads(meta.read_text()).get("encoder", d.name)
        dst = root / enc
        if not dst.exists():
            dst.symlink_to(d, target_is_directory=True)
        found.append(enc)
    return sorted(set(found))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--sweep", default="")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-dev", action="store_true")
    ap.add_argument(
        "--ablate", nargs="*", default=[], help="config:step1,step2,... (flag.scoring.ablate)"
    )
    a = ap.parse_args(argv)
    out = Path(os.environ.get("FLAG_OUT", "."))
    os.environ["FLAG_FEATURES"] = "/kaggle/tmp/features"
    os.environ["FLAG_RUNS"] = str(out / "runs")
    os.environ["FLAG_DOCS"] = str(out / "docs")
    print("features:", link_features(out), flush=True)

    paths = get_paths()
    paths.work.mkdir(parents=True, exist_ok=True)
    index = build_index(paths)
    index.to_parquet(paths.work / "index.parquet", index=False)
    for m in ("face", "voice"):
        files_table(index, m).to_parquet(paths.work / f"files_{m}s.parquet", index=False)
    from flag.validation.pairs import save_folds

    save_folds(paths.work / "folds.json", index[index.split == "train"])

    code_root = Path(__file__).resolve().parents[3]
    if any("face_finetune: true" in (code_root / c).read_text() for c in a.configs):
        from flag.models.train import vggface_top

        vggface_top()  # download the VGG-Face weights once, before parallel fold workers start
    from flag.run import run

    for cfg in a.configs:
        run(str(code_root / cfg), jobs=a.jobs, do_dev=not a.no_dev)
    for spec in a.ablate:
        cfg, steps = spec.split(":", 1)
        from flag.scoring.ablate import main as ablate_main

        ablate_main(["--config", str(code_root / cfg), "--steps", steps, "--jobs", str(a.jobs)])
    if a.sweep:
        from flag.sweep import main as sweep_main

        sweep_main([str(code_root / a.sweep), "--random", str(a.random), "--jobs", str(a.jobs)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
