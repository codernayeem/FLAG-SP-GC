"""Snapshot members for freezing (11-15 09:30). A snapshot of a trained run (patches.py train.snap_every; weights at
step T of the same deterministic training stream) becomes a normal member run dir that tv2.system freeze/verify can
read: <SNAPMEM>/<stamp>_<run>_s<T>/{config.yaml, models/seed<s>.pt, dev_sim.parquet}. dev_sim is computed exactly as
tv2.run does (dev part of tv2.run.sims: same Scorer, same held set, mean over seeds), so `verify` compares the frozen
rescore with an independent computation. No committed file is written.
usage: snapmember.py STEP RUN_NAME...     (RUN_NAME = a trained run with snapshots, e.g. p2r1_..._t2750_full)"""
import shutil
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import yaml

import patches  # noqa: F401  (model init patch: snapshot weights were trained with it)
import rambank  # noqa: F401  (in-RAM bank when the C: disk guard refuses a cache write)
from tv1 import data as D
from tv1 import score as S
from tv1 import split as SP
from tv1.train import project
from tv2.family import run_dir
from tv2.system import load_model, snapshot

SNAP = D.REPO / "tailor_data" / "work" / "v15" / "snaps"
SNAPMEM = D.REPO / "tailor_v7" / "x8" / "v15" / "snapmembers"


def build(run: str, step: int):
    name = f"{run}_s{step}"
    if list(SNAPMEM.glob(f"*_{name}/dev_sim.parquet")):
        print(f"exists {name}")
        return
    rd = run_dir(run)
    cks = sorted((SNAP / run).glob(f"seed*_step{step}.pt"))
    n_final = len(list((rd / "models").glob("seed*.pt")))
    assert cks and len(cks) == n_final, f"{run}: {len(cks)} step-{step} snapshots vs {n_final} seeds"
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    out = SNAPMEM / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{name}"
    (out / "models").mkdir(parents=True)
    cfg_m = dict(cfg, name=name, snapshot_of={"run": rd.name, "step": step})
    (out / "config.yaml").write_text(yaml.safe_dump(cfg_m, sort_keys=False))
    with snapshot(cfg.get("rows_snapshot")):  # same trainable rows as the run (tv2.run.run)
        _score(cfg, cks, out)
    print(f"built {out.name}: {len(cks)} seeds")


def _score(cfg, cks, out):
    fbank, vbank = D.bank("face", tuple(cfg["face"])), D.bank("voice", tuple(cfg["voice"]))
    held = SP.holdout_ids(cfg.get("split_seed", 0), cfg.get("split_fold"))
    pairs = D.dev_pairs()
    fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
    dev_all = []
    for ck in cks:
        s = int(ck.stem.split("_")[0][4:])
        dst = out / "models" / f"seed{s}.pt"
        shutil.copy2(ck, dst)
        ckpt = torch.load(dst, map_location="cpu", weights_only=False)
        model = load_model(ckpt)
        model.eval()
        sc = S.Scorer(cfg.get("score", {}), model, fbank, vbank, pd.Index(ckpt["id_index"]), held)
        dfz = project(model.face, D.dev_features("face", tuple(cfg["face"]), fu))
        dvz = project(model.voice, D.dev_features("voice", tuple(cfg["voice"]), vu))
        dev_all.append(sc.dev(pairs, pd.Index(fu), dfz, pd.Index(vu), dvz).to_numpy(np.float64))
    pairs.assign(sim=np.mean(dev_all, 0))[["pair_id", "track", "lang", "sim"]].to_parquet(out / "dev_sim.parquet")


if __name__ == "__main__":
    step = int(sys.argv[1])
    for r in sys.argv[2:]:
        build(r, step)
