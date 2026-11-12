"""tailor_v13/compliant: lever families read on the EVAL ESTIMATOR (USER 2026-11-12: "MUST use eval est").

Selection only: the estimator compares finished candidates (a family's 4 fold runs, mean of their eval similarities, vs
the baseline's 4 fold runs). Nothing is fitted on the eval labels: no weights, no statistics; every run is scored with
its own frozen config (training-only statistics, every pair on its own, no face flip), as tailor_v13/export_runs.py.

TV_ROOT=tailor_v7 PYTHONPATH=tailor_v13:tailor_v1:tailor_v2:tailor_v0:src CUDA_VISIBLE_DEVICES= nice .venv/bin/python \
    tailor_v13/compliant/eval_fam.py FAM [FAM...]      (BASES env: member kinds, default the two fn_r100_clip_l12 sets)
-> subs/eval/compliant/runs/<run>.npy, subs/eval/compliant/fam/<base>__<fam>.zip, tailor_v13/compliant/eval_fam.csv
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import export_runs as X  # noqa: E402  (lazy feature banks, caches)

RUNS = REPO / "subs" / "eval" / "compliant" / "runs"
FAM = REPO / "subs" / "eval" / "compliant" / "fam"
ROOTS = [REPO / "tailor_v7" / "runs", REPO / "tailor_v7" / "x8" / "runs"]
BASES = os.environ.get("BASES", "p2r1_fn_r100_clip_l12_g_peg_g09 p2r1_fn_r100_clip_l12_g_pemg").split()
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", re.M)
CELLS = ["ng_en", "ng_bn", "g_en", "g_bn"]


def run_dir(name: str) -> Path | None:
    c = [d for r in ROOTS for d in sorted(r.glob(f"*_{name}")) if (d / "models" / "seed2.pt").exists()]
    return sorted(c, key=lambda d: d.name)[-1] if c else None


def eval_sim(name: str, override: dict | None = None, otag: str = "") -> np.ndarray:
    """Mean over seeds of the run's eval similarity (higher = same), cached. override: score-config dict merged one
    level deep into the run's score config (as tv2.system.with_override), cached under otag."""
    p = RUNS / (f"{name}__{otag}.npy" if override else f"{name}.npy")
    if p.exists():
        return np.load(p)
    import torch
    import yaml

    from tv1 import data as D
    from tv1 import score as S
    from tv1 import split as SP
    from tv1.train import project
    from tv2 import evallists as EL
    from tv2.system import load_model, snapshot

    d = run_dir(name)
    cfg = yaml.safe_load(open(d / "config.yaml"))
    if override:
        from tv2.system import with_override
        cfg = with_override(cfg, override)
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
        es = []
        for ck in sorted(glob.glob(f"{d}/models/seed*.pt")):
            ckpt = torch.load(ck, map_location="cpu", weights_only=False)
            model = load_model(ckpt)
            sc = S.Scorer(cfg.get("score", {}), model, fb, vb, pd.Index(ckpt["id_index"]), held)
            es.append(sc.dev(ev, pd.Index(efu), project(model.face, efx), pd.Index(evu), project(model.voice, evx),
                             source="lists_eval").to_numpy())
    m = np.mean(es, 0)
    RUNS.mkdir(parents=True, exist_ok=True)
    np.save(p, m)
    return m


def eval_est(sim: np.ndarray, tag: str) -> dict:
    from tv1 import estimate as E
    from tv2 import evallists as EL

    ev = X._memo("ev", lambda: EL.pairs("eval"))
    FAM.mkdir(parents=True, exist_ok=True)
    z = E.write_dev_zip(pd.Series(sim, index=ev.index), ev, FAM / f"{tag}.zip")
    out = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "ground_truth_v0/eval/evaluate_submission.py"),
                          str(z)], capture_output=True, text=True, check=True).stdout
    v = [float(m.group(3)) for m in ROW.finditer(out)]
    assert len(v) == 4, out
    return {**dict(zip(CELLS, v)), "eval_est": float(np.mean(v))}


def fam_sim(member: str, override: dict | None = None, otag: str = "") -> np.ndarray | None:
    names = [f"{member}_k{k}" for k in (1, 2, 3, 4)]
    if not all(run_dir(n) for n in names):
        return None
    return np.mean([eval_sim(n, override, otag) for n in names], 0)


def main() -> None:
    fams = sys.argv[1:]
    rows = []
    for b in BASES:
        base = fam_sim(b)
        rb = {"base": b, "fam": "(baseline)", **eval_est(base, f"{b}__base")}
        rows.append(rb)
        print(rb, flush=True)
        for f in fams:
            s = fam_sim(f"{b}_{f}")
            if s is None:
                print("not ready:", b, f, flush=True)
                continue
            r = {"base": b, "fam": f, **eval_est(s, f"{b}__{f}")}
            r["d"] = r["eval_est"] - rb["eval_est"]
            rows.append(r)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    out = HERE / "eval_fam.csv"
    if out.exists():
        old = pd.read_csv(out)
        old = old[~old.set_index(["base", "fam"]).index.isin(df.set_index(["base", "fam"]).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
