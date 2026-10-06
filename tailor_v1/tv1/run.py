"""One experiment: python -m tv1.run configs/x.yaml [--set key=value ...]

Trains on every non-held-out identity, reports local CV (validation v3) and the dev estimator,
writes tailor_v1/runs/<stamp>_<name>/ and appends a row to tailor_v1/results.csv.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flag.metrics import eer
from tv1 import data as D
from tv1 import estimate as E
from tv1 import score as S
from tv1 import split as SP
from tv1.train import fit, project

ROOT = D.REPO / "tailor_v1"
RESULTS = ROOT / "results.csv"


def set_key(cfg: dict, dotted: str, value: str) -> None:
    *path, last = dotted.split(".")
    d = cfg
    for p in path:
        d = d.setdefault(p, {})
    d[last] = yaml.safe_load(value)


def cv_table(ff: np.ndarray, vv: np.ndarray, trials: SP.Trials, sim_fn) -> tuple[dict[str, float], np.ndarray]:
    s = sim_fn(ff[trials.face], vv[trials.voice], trials)
    return cv_from_scores(s, trials), s


def cv_from_scores(s: np.ndarray, trials: SP.Trials) -> dict[str, float]:
    out = {}
    for cell in np.unique(trials.cell):
        m = trials.cell == cell
        out[cell] = 100 * eer(trials.label[m], s[m])
    out["cv_overall"] = float(np.mean([out[c] for c in SP.CV_CELLS if c in out]))
    return out


def run(cfg: dict, log=print, estimate: bool = True) -> dict:
    t0 = time.time()
    name = cfg["name"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "runs" / f"{stamp}_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    fe, ve = tuple(cfg["face"]), tuple(cfg["voice"])
    fbank, vbank = D.bank("face", fe), D.bank("voice", ve)
    held = SP.holdout_ids(cfg.get("split_seed", 0))
    trials = SP.build_trials(held, cfg.get("split_seed", 0))
    log(f"[{name}] face {fe} {fbank.x.shape}, voice {ve} {vbank.x.shape}, held-out ids {len(held)}")

    model, id_index = fit(cfg, fbank, vbank, held, log=log)
    res = evaluate(cfg, model, id_index, fbank, vbank, held, trials, out_dir, estimate=estimate)
    res["minutes"] = (time.time() - t0) / 60
    finish(stamp, name, cfg, res, out_dir, log)
    return res


def evaluate(cfg: dict, model, id_index, fbank, vbank, held, trials, out_dir: Path, estimate: bool = True,
             dev_face=None) -> dict:
    """Local CV + dev estimator for a trained model. dev_face(sha1s) -> face INPUT features of dev faces
    (default: cached encoder features, D.dev_features)."""
    name = cfg["name"]
    fe, ve = tuple(cfg["face"]), tuple(cfg["voice"])
    fi, vi = np.unique(trials.face), np.unique(trials.voice)
    ff = np.zeros((len(fbank.x), model.face.net[-1].out_features), np.float32)
    vv = np.zeros((len(vbank.x), model.voice.net[-1].out_features), np.float32)
    ff[fi] = project(model.face, fbank.x[fi])
    vv[vi] = project(model.voice, vbank.x[vi])
    scoring = S.Scorer(cfg.get("score", {}), model, fbank, vbank, id_index, held)
    cv, cv_sim = cv_table(ff, vv, trials, scoring.cv)
    np.save(out_dir / "cv_sim.npy", cv_sim.astype(np.float32))
    res = {"cv": cv}
    if estimate:
        pairs = D.dev_pairs()
        fu, vu = pairs.face_sha1.unique(), pairs.voice_sha1.unique()
        dfx = dev_face(fu) if dev_face else D.dev_features("face", fe, fu)
        dfz = project(model.face, dfx)
        dvz = project(model.voice, D.dev_features("voice", ve, vu))
        sim = scoring.dev(pairs, pd.Index(fu), dfz, pd.Index(vu), dvz)
        pairs.assign(sim=sim.to_numpy())[["pair_id", "track", "lang", "sim"]].to_parquet(out_dir / "dev_sim.parquet")
        zp = E.write_dev_zip(sim, pairs, out_dir / f"{name}.zip")
        res["est"] = E.estimate(zp)
        res["zip"] = str(zp.relative_to(D.REPO))
    return res


def finish(stamp: str, name: str, cfg: dict, res: dict, out_dir: Path, log=print) -> None:
    (out_dir / "result.json").write_text(json.dumps(res, indent=1))
    append_row(stamp, name, cfg, res)
    log(summary(name, res))


def summary(name: str, res: dict) -> str:
    cv = res["cv"]
    s = f"[{name}] CV {cv['cv_overall']:.2f} (" + " ".join(f"{k}={v:.1f}" for k, v in cv.items() if k != "cv_overall") + ")"
    if "est" in res:
        e = res["est"]
        s += f"\n[{name}] EST {e['overall']:.2f} (ng_en {e['ng_en']:.2f} ng_bn {e['ng_bn']:.2f} g_en {e['g_en']:.2f} g_bn {e['g_bn']:.2f})"
    return s + f"  [{res['minutes']:.1f} min]"


def append_row(stamp: str, name: str, cfg: dict, res: dict) -> None:
    row = {"stamp": stamp, "name": name, **{f"cv:{k}": round(v, 2) for k, v in res["cv"].items()}}
    for k, v in res.get("est", {}).items():
        row[f"est:{k}"] = round(v, 2)
    row["minutes"] = round(res["minutes"], 1)
    row["config"] = json.dumps(cfg, sort_keys=True)
    df = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--name")
    ap.add_argument("--no-est", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg = copy.deepcopy(cfg)
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_key(cfg, k, v)
    if a.name:
        cfg["name"] = a.name
    run(cfg, estimate=not a.no_est)


if __name__ == "__main__":
    main()
