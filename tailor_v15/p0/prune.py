"""P0b pruning after training (PLAN_B; USER "model pruning"). Written 2026-11-15 14:45 before reading. Eval estimator,
not CodaBench. Members: all10 @2500 (60 heads, stored step-2500 snapshots). Each head's two linear projections are
changed after training, then scored as p0/heads.py. Transforms (nothing fitted on eval data):
  rank r : both towers' outputs projected onto the top-r left singular subspace of [W_face | W_voice] (the shared
           embedding space), r in 32, 64, 96, 128, 192 (r >= dim = no-op)
  mag p  : magnitude pruning, the fraction p of smallest |w| of each projection set to 0, p in 0.3, 0.5, 0.7, 0.9
Out: prune.csv (bag reading per transform, vs the untouched bag)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import heads as HD  # noqa: E402
import read as R  # noqa: E402
import read_combo as C  # noqa: E402

TF = [("none", None)] + [(f"rank{r}", ("rank", r)) for r in (32, 64, 96, 128, 192)] + \
     [(f"mag{int(p * 100)}", ("mag", p)) for p in (0.3, 0.5, 0.7, 0.9)]


def last_linear(tower):
    import torch.nn as nn
    return [m for m in tower.net if isinstance(m, nn.Linear)][-1]


def apply(model, tf):
    import torch
    if tf is None:
        return
    lf, lv = last_linear(model.face), last_linear(model.voice)
    with torch.no_grad():
        if tf[0] == "rank":
            W = torch.cat([lf.weight, lv.weight], 1)
            U = torch.linalg.svd(W, full_matrices=False)[0][:, : tf[1]]
            P = U @ U.T
            for l in (lf, lv):
                l.weight.copy_(P @ l.weight)
                l.bias.copy_(P @ l.bias)
        else:
            for l in (lf, lv):
                w = l.weight
                th = w.abs().flatten().kthvalue(max(1, int(tf[1] * w.numel()))).values
                w.mul_((w.abs() > th).float())


def run_sims(run: str) -> dict[str, list[np.ndarray]]:
    import torch
    import yaml

    from tv1 import data as D
    from tv1 import score as S
    from tv1 import split as SP
    from tv1.train import project
    from tv2 import evallists as EL
    from tv2.system import load_model, snapshot

    X = HD.X
    d = C._run_dir(run)
    cfg = yaml.safe_load(open(d / "config.yaml"))
    out = {n: [] for n, _ in TF}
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
        for p in sorted((HD.SNAP / run).glob("seed*_step2500.pt")):
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            for n, tf in TF:
                model = load_model(ckpt)
                model.eval()
                apply(model, tf)
                sc = S.Scorer(cfg.get("score", {}), model, fb, vb, pd.Index(ckpt["id_index"]), held)
                out[n].append(sc.dev(ev, pd.Index(efu), project(model.face, efx), pd.Index(evu),
                                     project(model.voice, evx), source="lists_eval").to_numpy())
    return out


def main():
    runs = [f"{C.B}{s}_full" for s in C.RUNS if "late55" not in s]
    acc = {n: [] for n, _ in TF}
    for r in runs:
        o = run_sims(r)
        for n in acc:
            acc[n] += o[n]
        print(r, len(o["none"]), flush=True)
    ref = np.mean(acc["none"], 0)
    rows = [{"tf": n, "heads": len(acc[n]), **R.reading(np.mean(acc[n], 0), ref)} for n, _ in TF]
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "prune.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
