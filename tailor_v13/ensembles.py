"""tailor_v13 export step E (USER 2026-11-12 "mad level ensemble"): score-level ensembles (equal mean of member
similarities, as the frozen systems do; no normalisation, every pair scored on its own) of the exported heads,
system members and systems. Members are chosen by dev estimator and / or CV only (no eval-set reading).

Families: top-K by dev est, top-K by CV, top-K by mean rank, greedy forward on dev est and on CV, pools (all full /
holdout / fold heads, per member kind, per face set, p032-family members), and top-K systems.
PYTHONPATH=tailor_v1:tailor_v2:tailor_v0:src:tailor_v9 nice .venv/bin/python tailor_v13/ensembles.py
-> subs/eval/ens/ens__<name>.zip, subs/eval/ens/index_ens.json / .csv
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tailor_v9"))
import cues as C  # noqa: E402
from flag.submit import read_zip  # noqa: E402
from tv1 import data as D  # noqa: E402
from tv1 import estimate as E  # noqa: E402
from tv1 import split as SP  # noqa: E402
from tv1.run import cv_from_scores  # noqa: E402
from tv2 import evallists as EL  # noqa: E402

REPO = D.REPO
ALL, ENS = REPO / "subs/eval/all", REPO / "subs/eval/ens"
DEVZ = REPO / "tailor_data/work/export/devzips"
KS = (3, 5, 8, 12, 16, 24, 32, 48, 64, 96, 128)
ROW = re.compile(r"^(no_gender|gender)\s+(English|Bangla)\s+\w+\s+\d+\s+\d+\s+([0-9.]+)%", re.M)


def zip_sims(path: Path, pairs: pd.DataFrame) -> np.ndarray:
    sub = read_zip(path)
    out = np.full(len(pairs), np.nan)
    for (t, lang), s in sub.items():
        m = ((pairs.track == t) & (pairs.lang == lang)).to_numpy()
        out[m] = -s.reindex(pairs.pair_id[m].to_numpy()).to_numpy()  # zips hold -similarity (SCORE_SIGN)
    assert not np.isnan(out).any(), path
    return out


def official(z: Path) -> dict:
    out = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "ground_truth_v0/new/evaluate_submission.py"), str(z)],
                         capture_output=True, text=True, check=True).stdout
    v = {f"{m.group(1)}/{m.group(2)}": float(m.group(3)) for m in ROW.finditer(out)}
    return {"dev_est": float(np.mean(list(v.values()))), **{f"dev_est_{k.replace('/', '_')}": x for k, x in v.items()}}


def cv_lookup() -> dict:
    """run name -> cv_sim of its fold-0 holdout run (split seed 0, no fold), for ensemble CV."""
    out = {}
    for d in sorted(set(Path(p).parent for p in __import__("glob").glob(str(REPO / "tailor_v*/runs/*/cv_sim.npy"))
                        + __import__("glob").glob(str(REPO / "tailor_v7/x8/runs/*/cv_sim.npy")))):
        try:
            cfg = yaml.safe_load((d / "config.yaml").read_text())
        except Exception:
            continue
        if cfg.get("holdout", True) is False or cfg.get("split_fold") or cfg.get("split_seed", 0) != 0:
            continue
        out[cfg.get("name", d.name.split("_", 1)[1])] = d / "cv_sim.npy"
    return out


def main() -> None:
    ENS.mkdir(parents=True, exist_ok=True)
    dev, ev = D.dev_pairs(), EL.pairs("eval")
    lab = pd.read_csv(C.LAB, dtype={"pair_id": str})[["pair_id", "track", "label"]]
    trials = SP.build_trials(SP.holdout_ids(0), 0)
    cvp = cv_lookup()
    runs = pd.read_csv(REPO / "tailor_v13/runs/export_runs.csv")
    inv = pd.read_csv(REPO / "tailor_v13/runs/export_inventory.csv").set_index("run_dir")
    sysx = pd.read_csv(REPO / "tailor_v13/runs/export_systems.csv")
    pool = []  # (id, kind, name, dev sims, eval sims, cv name, meta)
    for r in runs.itertuples():
        if not isinstance(getattr(r, "eval_zip", None), str):
            continue
        i = inv.loc[r.run_dir]
        kind = "full" if not i.holdout else ("fold" if not pd.isna(i.split_fold) else "holdout")
        dsim = pd.read_parquet(REPO / r.run_dir / "dev_sim.parquet")
        assert (dsim.pair_id.to_numpy() == dev.pair_id.to_numpy()).all()
        pool.append({"id": os.path.basename(r.eval_zip), "kind": kind, "name": i["name"], "face": i.face,
                     "dev": dsim.sim.to_numpy(np.float64), "eval": zip_sims(REPO / r.eval_zip, ev),
                     "cvname": i["name"].removesuffix("_full") if kind != "fold" else None})
    for r in sysx.itertuples():
        if not isinstance(getattr(r, "eval_zip", None), str):
            continue
        tag = Path(r.eval_zip).stem
        e = {"id": os.path.basename(r.eval_zip), "kind": "system" if r.kind == "system" else "member",
             "name": r.system if r.kind == "system" else r.member, "system": r.system,
             "face": getattr(r, "face", ""), "dev": zip_sims(DEVZ / f"{tag}.zip", dev),
             "eval": zip_sims(REPO / r.eval_zip, ev),
             "cvname": None if r.kind == "system" else str(r.member).removesuffix("_full")}
        pool.append(e)
    print(f"pool: {pd.Series([p['kind'] for p in pool]).value_counts().to_dict()}", flush=True)
    for p in pool:
        p["dev_fast"] = C.new_eer(p["dev"], dev, lab)["overall"]
        f = cvp.get(p["cvname"]) if p["cvname"] else None
        p["cv_sim"] = np.load(f).astype(np.float64) if f is not None else None
        if p["cv_sim"] is not None and len(p["cv_sim"]) != len(trials.cell):
            p["cv_sim"] = None
        p["cv"] = cv_from_scores(p["cv_sim"], trials)["cv_overall"] if p["cv_sim"] is not None else None
    heads = [p for p in pool if p["kind"] != "system"]
    systems = [p for p in pool if p["kind"] == "system"]
    by_dev = sorted(heads, key=lambda p: p["dev_fast"])
    with_cv = [p for p in heads if p["cv"] is not None]
    by_cv = sorted(with_cv, key=lambda p: p["cv"])
    rk = pd.DataFrame({"i": range(len(with_cv)), "d": [p["dev_fast"] for p in with_cv], "c": [p["cv"] for p in with_cv]})
    by_rank = [with_cv[i] for i in (rk.d.rank() + rk.c.rank()).sort_values().index]
    ens: dict[str, list] = {}
    for k in KS:
        if k <= len(by_dev):
            ens[f"topdev{k}"] = by_dev[:k]
        if k <= len(by_cv):
            ens[f"topcv{k}"] = by_cv[:k]
            ens[f"toprank{k}"] = by_rank[:k]
    ens["all_heads"] = heads
    for kind in ("full", "holdout", "fold", "member"):
        ens[f"all_{kind}"] = [p for p in heads if p["kind"] == kind]
    for kname, pat in (("fn_r100_clip", "fn_r100_clip_l12"), ("fn_r100_fc7", "fn_r100_fc7_clip"), ("farl", "farl_cliph"),
                       ("mlp", "p2r1_mlp_l12"), ("mlpk", r"mlp(r100|fc7r|farl)")):
        ens[f"kind_{kname}"] = [p for p in heads if re.search(pat, p["name"])]
    ens["face_peg"] = [p for p in heads if "pe_core_g14" in str(p["face"])]
    ens["face_pemg"] = [p for p in heads if "metaclip2_g14" in str(p["face"])]
    ens["p032_members_all_kinds"] = [p for p in heads if re.search(r"_(g_peg|g_pemg)(_s0|_s345)?(_g09)?(_full)?$", p["name"])]
    for k in (2, 3, 5, 8):
        ens[f"topsys{k}"] = sorted(systems, key=lambda p: p["dev_fast"])[:k]

    def greedy(cands, score, n=24):
        sel, best, acc = [], 1e9, None
        for _ in range(n):
            trial = [(score((acc + p["_x"]) / (len(sel) + 1) if acc is not None else p["_x"]), j)
                     for j, p in enumerate(cands) if p not in sel]
            v, j = min(trial)
            if v >= best - 1e-3:
                break
            sel.append(cands[j])
            acc = cands[j]["_x"] if acc is None else acc + cands[j]["_x"]
            best = v
        return sel

    top = by_dev[:80]
    for p in top:
        p["_x"] = p["dev"]
    ens["greedy_dev"] = greedy(top, lambda s: C.new_eer(s, dev, lab)["overall"])
    top = by_cv[:80]
    for p in top:
        p["_x"] = p["cv_sim"]
    ens["greedy_cv"] = greedy(top, lambda s: cv_from_scores(s, trials)["cv_overall"])
    rows = []
    for name, mem in ens.items():
        if len(mem) < 2:
            continue
        ids = [p["id"] for p in mem]
        zd = E.write_dev_zip(pd.Series(np.mean([p["dev"] for p in mem], 0), index=dev.index), dev, DEVZ / f"ens__{name}.zip")
        ze = E.write_dev_zip(pd.Series(np.mean([p["eval"] for p in mem], 0), index=ev.index), ev, ENS / f"ens__{name}.zip")
        cvs = [p["cv_sim"] for p in mem if p["cv_sim"] is not None]
        cv = cv_from_scores(np.mean(cvs, 0), trials)["cv_overall"] if len(cvs) == len(mem) else None
        rows.append({"zip": ze.name, "name": name, "n_members": len(mem), **official(zd), "cv": cv,
                     "cv_note": None if cv is not None else f"{len(cvs)} of {len(mem)} members have a fold-0 CV",
                     "members": ids})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "members"}, flush=True)
    df = pd.DataFrame(rows)
    df["rank_dev_est"] = df.dev_est.rank(method="min").astype(int)
    df["rank_cv"] = df.cv.rank(method="min")
    df = df.sort_values("dev_est").reset_index(drop=True)
    (ENS / "index_ens.json").write_text(json.dumps({
        "what": "score-level ensembles (equal mean of member similarities) of the zips in ../all; members chosen by dev "
                "estimator and / or CV only. dev_est = ground-v0 dev estimator (not CodaBench); cv = fold-0 holdout CV of "
                "the member mix (only when every member has one). greedy_dev is selected ON the dev estimator itself.",
        "ranking_by_dev_est": df.zip.tolist(), "ranking_by_cv": df.dropna(subset=["cv"]).sort_values("cv").zip.tolist(),
        "entries": json.loads(df.to_json(orient="records"))}, indent=1))
    df.drop(columns=["members"]).to_csv(ENS / "index_ens.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[["zip", "n_members", "dev_est", "cv", "rank_dev_est", "rank_cv"]].to_string(index=False))


if __name__ == "__main__":
    main()
