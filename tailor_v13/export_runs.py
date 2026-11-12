"""tailor_v13 export step B (USER 2026-11-12): an eval submission zip per run (head) with dev estimator < 18, scored
with the run's own config (training-only statistics, every pair on its own, no face flip). Reproduction check: the
same code re-scores dev and is compared with the run's stored dev predictions (max |diff| in the output).

Feature banks are read lazily (only the 40k rows the gender direction needs), so no new 5-12 GB bank caches.
PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES= nice .venv/bin/python tailor_v13/export_runs.py
-> subs/eval/all/run__<name>.zip, tailor_v13/runs/export_runs.csv
"""

from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "subs" / "eval" / "all"


_XCACHE: dict = {}
_CACHE: dict = {}


def _patch_caches() -> None:
    """Per-process caches for the parts that do not depend on the model: age calibration (held ids, voice age,
    rows present), the eval / dev pair tables and the dev / eval features of an encoder list."""
    from tv1 import attrs as A
    from tv1 import data as D

    if getattr(A, "_v13_cached", False):
        return
    orig = A.age_calibration

    def cached(held, per_id=20, voice_age="age"):
        k = ("cal", frozenset(held), per_id, voice_age, len(D.rows_table("face")))
        if k not in _CACHE:
            _CACHE[k] = orig(held, per_id=per_id, voice_age=voice_age)
        return _CACHE[k]

    A.age_calibration = cached
    A._v13_cached = True


def _memo(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


class LazyX:
    """bank.x stand-in: x[rows] gathers the concatenated features of those rows from the per-encoder caches."""

    def __init__(self, rows: pd.DataFrame, encoders: list[str]):
        self.rows, self.enc = rows.reset_index(drop=True), encoders

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        from tv1 import data as D

        idx = np.asarray(idx)
        key = (len(self.rows), tuple(self.enc), hash(idx.tobytes()))  # same rows + encoders -> same features
        if key in _XCACHE:
            return _XCACHE[key].astype(np.float32)
        sub = self.rows.iloc[idx]
        out = None
        for src, g in sub.groupby("source", sort=False):
            f = D.features(src, self.enc, g.sha1.to_numpy()).astype(np.float32)
            if out is None:
                out = np.zeros((len(idx), f.shape[1]), np.float32)
            out[np.flatnonzero((sub.source == src).to_numpy())] = f
        _XCACHE[key] = out.astype(np.float16)  # half the memory; project() casts back to float32
        return out


def one(item: tuple[str, str]) -> dict:
    import torch
    import yaml

    from tv1 import data as D
    from tv1 import estimate as E
    from tv1 import score as S
    from tv1 import split as SP
    from tv1.train import project
    from tv2 import evallists as EL
    from tv2.system import load_model, snapshot

    d, tag = item
    cfg = yaml.safe_load(open(f"{d}/config.yaml"))
    r = {"name": tag, "run_dir": os.path.relpath(d, REPO)}
    out = OUT / f"run__{tag}.zip"
    try:
        with snapshot(cfg.get("rows_snapshot")):
            fe, ve = list(cfg["face"]), list(cfg["voice"])
            fb = D.Bank(LazyX(D.rows_table("face"), fe), D.rows_table("face"))
            vb = D.Bank(LazyX(D.rows_table("voice"), ve), D.rows_table("voice"))
            held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
            _patch_caches()
            dev, ev = _memo("dev", D.dev_pairs), _memo("ev", lambda: EL.pairs("eval"))
            dfu, dvu, efu, evu = dev.face_sha1.unique(), dev.voice_sha1.unique(), ev.face_sha1.unique(), ev.voice_sha1.unique()
            dfx = _memo(("df", tuple(fe)), lambda: D.dev_features("face", tuple(fe), dfu))
            dvx = _memo(("dv", tuple(ve)), lambda: D.dev_features("voice", tuple(ve), dvu))
            efx = _memo(("ef", tuple(fe)), lambda: D.features("lists_eval", fe, efu).astype(np.float32))
            evx = _memo(("ev", tuple(ve)), lambda: D.features("lists_eval", ve, evu).astype(np.float32))
            ds, es = [], []
            for ck in sorted(glob.glob(f"{d}/models/seed*.pt")):
                ckpt = torch.load(ck, map_location="cpu", weights_only=False)
                model = load_model(ckpt)
                sc = S.Scorer(cfg.get("score", {}), model, fb, vb, pd.Index(ckpt["id_index"]), held)
                ds.append(sc.dev(dev, pd.Index(dfu), project(model.face, dfx), pd.Index(dvu), project(model.voice, dvx)).to_numpy())
                es.append(sc.dev(ev, pd.Index(efu), project(model.face, efx), pd.Index(evu), project(model.voice, evx),
                                 source="lists_eval").to_numpy())
        ref = pd.read_parquet(f"{d}/dev_sim.parquet").sim.to_numpy()
        r["dev_repro_maxdiff"] = float(np.abs(np.mean(ds, 0) - ref).max())
        E.write_dev_zip(pd.Series(np.mean(es, 0), index=ev.index), ev, out)
        r["eval_zip"] = os.path.relpath(out, REPO)
    except Exception as e:  # noqa: BLE001  (missing eval features, refused legacy scoring, ...)
        r["error"] = repr(e)[:300]
    with open(REPO / "tailor_v13/runs/export_runs.jsonl", "a") as fh:  # one line per head, written as it finishes
        fh.write(__import__("json").dumps(r) + "\n")
    print(r, flush=True)
    return r


def _init_worker() -> None:
    import torch

    torch.set_num_threads(4)


def group(items: list) -> list:
    # one encoder combination per group: drop the previous combination's features (memory), keep the rest
    _XCACHE.clear()
    for k in [k for k in _CACHE if isinstance(k, tuple) and k[0] in ("df", "dv", "ef", "ev")]:
        del _CACHE[k]
    return [one(it) for it in items]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(REPO / "tailor_v13/runs/export_inventory.csv")
    maxdev = float(os.environ.get("MAXDEV", 18))  # USER 2026-11-12: first < 18, then up to 20
    inv = inv[(inv.dev_est < maxdev) & inv.compliant].copy()
    # unique, readable tags: run name, + short stamp when a name occurs twice
    stamp = inv.run_dir.map(lambda p: os.path.basename(p).split("_", 1)[0])
    dup = inv.name.duplicated(keep=False)
    inv["tag"] = np.where(dup, inv.name + "__" + stamp, inv.name)
    jl = REPO / "tailor_v13/runs/export_runs.jsonl"
    done = {__import__("json").loads(x)["name"] for x in jl.read_text().splitlines()} if jl.exists() else set()
    todo = [(str(REPO / d), t) for d, t in zip(inv.run_dir, inv.tag) if t not in done]
    print(f"{len(inv)} runs with dev est < {maxdev}; {len(todo)} to export", flush=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    combo = dict(zip(inv.tag, inv.face + "|" + inv.voice))
    groups: dict = {}
    for it in todo:
        groups.setdefault(combo[it[1]], []).append(it)
    jobs = sorted(groups.values(), key=len, reverse=True)
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        rows = [r for g in ex.map(group, jobs) for r in g]
    import json
    df = pd.DataFrame([json.loads(x) for x in jl.read_text().splitlines()]).drop_duplicates("name", keep="last")
    df.to_csv(REPO / "tailor_v13/runs/export_runs.csv", index=False)
    print(df.drop(columns=[c for c in ("error",) if c in df]).describe().round(4))
    if "error" in df:
        print("errors:", df.error.notna().sum(), df.error.dropna().str[:80].value_counts().head(10).to_dict())


if __name__ == "__main__":
    main()
