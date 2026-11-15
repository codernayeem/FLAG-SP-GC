"""P0e per-head scores (PLAN_B addendum; USER 2026-11-15 "seed luck"). Eval similarity of every stored head = one
(run, seed, step) checkpoint, scored exactly as eval_fam.eval_sim scores a run (same Scorer, frozen config), but per
seed instead of the seed mean. Cache: tailor_data/work/v15/heads/<run>/seed<s>_step<t>.npy (float32).
Insight tool: reads nothing but eval INPUTS; labels are only used by the readers.
usage: heads.py [RUN ...]   (default: the 12 snapshot full runs + their _t2750 retrains)"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import read as R  # noqa: E402  (paths, patches)
import read_combo as C  # noqa: E402

F = R.F
X = F.X
SNAP = R.REPO / "tailor_data" / "work" / "v15" / "snaps"
OUT = R.REPO / "tailor_data" / "work" / "v15" / "heads"


def ckpts(run: str) -> list[tuple[int, int, Path]]:
    """(seed, step, path) of every stored head of a run: snapshots + final weights (step = train.steps)."""
    import yaml
    d = C._run_dir(run)
    cfg = yaml.safe_load(open(d / "config.yaml"))
    last = int(cfg["train"]["steps"])
    out = []
    for f in sorted((SNAP / run).glob("seed*_step*.pt")):
        s, t = map(int, re.match(r"seed(\d+)_step(\d+)", f.stem).groups())
        out.append((s, t, f))
    if not run.endswith("_t2750_full"):  # t2750 retrains: final weights equal the original run's final
        for f in sorted((d / "models").glob("seed*.pt")):
            out.append((int(f.stem[4:]), last, f))
    return out


def score_run(run: str) -> int:
    import torch
    import yaml

    from tv1 import data as D
    from tv1 import score as S
    from tv1 import split as SP
    from tv1.train import project
    from tv2 import evallists as EL
    from tv2.system import load_model, snapshot

    todo = [(s, t, p) for s, t, p in ckpts(run) if not (OUT / run / f"seed{s}_step{t}.npy").exists()]
    if not todo:
        return 0
    (OUT / run).mkdir(parents=True, exist_ok=True)
    d = C._run_dir(run)
    cfg = yaml.safe_load(open(d / "config.yaml"))
    with snapshot(cfg.get("rows_snapshot")):
        fe, ve = list(cfg["face"]), list(cfg["voice"])
        fb = D.Bank(X.LazyX(D.rows_table("face"), fe), D.rows_table("face"))
        vb = D.Bank(X.LazyX(D.rows_table("voice"), ve), D.rows_table("voice"))
        held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
        X._patch_caches()
        ev = X._memo("ev", lambda: EL.pairs("eval"))
        efu, evu = ev.face_sha1.unique(), ev.voice_sha1.unique()
        efx = X._memo(("ef", tuple(fe)), lambda: D.features("lists_eval", fe, efu).astype(np.float32))
        evx = X._memo(("ev", tuple(ve)), lambda: D.features("lists_eval", ve, evu).astype(np.float32))
        for s, t, p in todo:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            model = load_model(ckpt)
            model.eval()
            sc = S.Scorer(cfg.get("score", {}), model, fb, vb, pd.Index(ckpt["id_index"]), held)
            sim = sc.dev(ev, pd.Index(efu), project(model.face, efx), pd.Index(evu), project(model.voice, evx),
                         source="lists_eval").to_numpy()
            np.save(OUT / run / f"seed{s}_step{t}.npy", sim.astype(np.float32))
    return len(todo)


def default_runs() -> list[str]:
    runs = [f"{C.B}{s}_full" for s in C.RUNS]
    runs += [f"{C.B}{s}_t2750_full" for s in C.RUNS if "late55" not in s]
    return runs


if __name__ == "__main__":
    for r in sys.argv[1:] or default_runs():
        t0 = time.time()
        n = score_run(r)
        print(f"{r}: {n} heads in {time.time() - t0:.0f}s", flush=True)
